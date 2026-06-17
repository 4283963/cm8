from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from datetime import datetime
import numpy as np

from backend.core.database import get_db
from backend.models import models
from backend.schemas import schemas
from backend.algorithms.infrared_denoiser import denoise_infrared_files
from backend.algorithms.point_cloud_filter import (
    PointCloudFilter,
    cluster_tree_points,
    cluster_power_line_points,
)
from backend.algorithms.distance_calculator import (
    ClearanceDistanceCalculator,
    get_available_safety_thresholds,
)
from backend.algorithms.mock_generator import MockInspectionDataGenerator
from backend.routers.tree_growth_router import save_growth_history_for_inspection, _convert_numpy_to_native
from backend.algorithms.tree_growth_predictor import TreeGrowthPredictor

router = APIRouter(prefix="/api/inspection", tags=["巡检管理"])


@router.post("/upload", response_model=dict)
def upload_inspection_data(
    data: schemas.PointCloudUpload,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
):
    record = models.InspectionRecord(
        task_name=data.task_name,
        line_name=data.line_name,
        tower_range=data.tower_range,
        drone_id=data.drone_id,
        weather=data.weather,
        temperature=data.temperature,
        status="pending",
        total_points=len(data.raw_point_cloud),
    )
    db.add(record)
    db.flush()

    raw_data_dir = "backend/data/raw"
    import os
    os.makedirs(raw_data_dir, exist_ok=True)

    import json
    raw_file_path = os.path.join(raw_data_dir, f"inspection_{record.id}_raw.json")
    with open(raw_file_path, "w") as f:
        json.dump({
            "point_cloud": data.raw_point_cloud,
            "infrared_matrix": data.infrared_image_matrix,
        }, f)

    db.commit()
    db.refresh(record)

    return {
        "message": "数据上传成功，已创建巡检任务",
        "inspection_id": record.id,
        "status": record.status,
        "total_points": record.total_points,
        "next_step": "调用 /api/inspection/{id}/process 开始数据处理",
    }


@router.post("/{inspection_id}/process", response_model=dict)
def process_inspection(
    inspection_id: int,
    config: schemas.ProcessingConfig,
    db: Session = Depends(get_db),
):
    record = db.query(models.InspectionRecord).filter(
        models.InspectionRecord.id == inspection_id
    ).first()

    if not record:
        raise HTTPException(status_code=404, detail="巡检记录不存在")

    record.status = "processing"
    db.commit()

    processing_warnings = []
    denoise_stats = None
    filter_stats = {
        "total_points": 0,
        "kept_points": 0,
        "ground_points": 0,
        "power_line_points": 0,
        "tree_points": 0,
        "warning": "not_started",
    }
    line_clusters = []
    tree_clusters = []
    distance_results = []
    summary_report = {
        "overall_risk_level": "未知",
        "severe_count": 0,
        "danger_count": 0,
        "caution_count": 0,
        "normal_count": 0,
        "warning": "calculation_skipped",
    }
    warning_count = 0

    try:
        import json
        raw_file_path = f"backend/data/raw/inspection_{inspection_id}_raw.json"
        with open(raw_file_path, "r") as f:
            raw_data = json.load(f)

        point_cloud_list = raw_data.get("point_cloud", [])
        infrared_matrix = raw_data.get("infrared_matrix")

        if len(point_cloud_list) == 0:
            processing_warnings.append("点云数据为空")
            record.status = "completed_with_warnings"
            record.remark = "警告: 点云数据为空，无法进行完整分析"
            record.filtered_points = 0
            record.warning_count = 0
            db.commit()
            db.refresh(record)
            return {
                "message": "处理完成（含警告）",
                "inspection_id": inspection_id,
                "status": record.status,
                "warnings": processing_warnings,
                "statistics": {
                    "filter": filter_stats,
                    "denoise": denoise_stats,
                    "summary_report": summary_report,
                },
                "line_count": 0,
                "tree_cluster_count": 0,
                "warning_count": 0,
            }

        points_array = []
        for pt in point_cloud_list:
            row = [
                pt.get("x", 0),
                pt.get("y", 0),
                pt.get("z", 0),
                pt.get("intensity", 0),
                pt.get("classification", 0),
            ]
            points_array.append(row)
        points_np = np.array(points_array, dtype=np.float64)

        try:
            if infrared_matrix:
                _, denoise_stats = denoise_infrared_files(
                    [infrared_matrix], strength=config.denoise_strength
                )
                if denoise_stats.get("failed_files", 0) > 0:
                    processing_warnings.append(
                        f"红外降噪: {denoise_stats['failed_files']}个文件处理失败"
                    )
        except Exception as e:
            processing_warnings.append(f"红外降噪模块异常，已跳过: {str(e)}")
            denoise_stats = {"error": str(e), "skipped": True}

        try:
            pc_filter = PointCloudFilter(
                min_tree_height=config.min_tree_height,
                max_weed_height=config.max_weed_height,
                bird_filter_radius=config.bird_filter_radius,
                min_bird_cluster=config.min_bird_cluster,
            )
            filtered_points, filter_stats = pc_filter.filter_point_cloud(points_np)

            if filter_stats.get("warning"):
                processing_warnings.append(f"点云滤波: {filter_stats['warning']}")

            if len(filtered_points) == 0:
                processing_warnings.append("点云滤波后无有效数据，后续分析跳过")
            else:
                ground_mask = filtered_points[:, 3] == 2
                line_mask = filtered_points[:, 3] == 11
                tree_mask = filtered_points[:, 3] == 5
                line_points = filtered_points[line_mask][:, :4]
                tree_points = filtered_points[tree_mask][:, :4]

                try:
                    line_clusters = cluster_power_line_points(line_points)
                except Exception as e:
                    processing_warnings.append(f"高压线聚类失败，已跳过: {str(e)}")
                    line_clusters = []

                try:
                    tree_labels, tree_clusters = cluster_tree_points(tree_points)
                except Exception as e:
                    processing_warnings.append(f"树木聚类失败，已跳过: {str(e)}")
                    tree_clusters = []

                try:
                    calculator = ClearanceDistanceCalculator(
                        voltage_level=config.voltage_level,
                        custom_threshold=config.custom_safety_distance,
                    )
                    distance_results = calculator.compute_tree_line_distances(
                        tree_clusters, line_clusters
                    )
                    summary_report = calculator.generate_summary_report(distance_results)
                except Exception as e:
                    processing_warnings.append(f"距离计算失败，已跳过: {str(e)}")
                    summary_report = {"error": str(e), "skipped": True}

        except Exception as e:
            processing_warnings.append(f"点云处理主流程异常: {str(e)}")
            filter_stats = {"error": str(e), "warning": "fatal_error"}

        for lc in line_clusters:
            try:
                power_line = models.PowerLine(
                    inspection_id=inspection_id,
                    line_phase=lc["phase"],
                    voltage_level=config.voltage_level,
                    point_count=lc["point_count"],
                    min_height=lc["min_height"],
                    max_height=lc["max_height"],
                    avg_height=lc["avg_height"],
                )
                db.add(power_line)
                db.flush()

                pts = lc["points"]
                for seq, pt in enumerate(pts):
                    db.add(models.PowerLinePoint(
                        line_id=power_line.id,
                        x=float(pt[0]),
                        y=float(pt[1]),
                        z=float(pt[2]),
                        sequence=seq,
                    ))
            except Exception as e:
                processing_warnings.append(f"保存高压线{lc.get('phase')}数据失败: {e}")
                db.rollback()

        for tc in tree_clusters:
            try:
                tree_cluster = models.TreeCluster(
                    inspection_id=inspection_id,
                    cluster_id=tc["cluster_id"],
                    point_count=tc["point_count"],
                    center_x=tc["center_x"],
                    center_y=tc["center_y"],
                    top_z=tc["top_z"],
                    base_z=tc["base_z"],
                    tree_height=tc["tree_height"],
                    crown_radius=tc["crown_radius"],
                )
                db.add(tree_cluster)
                db.flush()

                pts = tc["points"]
                sample_size = min(len(pts), 200)
                if len(pts) > sample_size:
                    sample_indices = np.random.choice(len(pts), sample_size, replace=False)
                else:
                    sample_indices = np.arange(len(pts))
                for idx in sample_indices:
                    pt = pts[idx]
                    db.add(models.TreePoint(
                        cluster_id=tree_cluster.id,
                        x=float(pt[0]),
                        y=float(pt[1]),
                        z=float(pt[2]),
                    ))
            except Exception as e:
                processing_warnings.append(f"保存树木#{tc.get('cluster_id')}数据失败: {e}")
                db.rollback()

        warning_count = 0
        for dr in distance_results:
            try:
                if dr.warning_level in ["severe", "danger", "caution"]:
                    warning_count += 1
                    warning = models.SafetyWarning(
                        inspection_id=inspection_id,
                        warning_level=dr.warning_level,
                        warning_type=dr.warning_type,
                        power_line_phase=dr.power_line_phase,
                        tree_cluster_id=dr.tree_cluster_id,
                        clearance_distance=dr.clearance_distance_3d,
                        safety_threshold=dr.safety_threshold,
                        margin=dr.margin,
                        closest_line_point_x=float(dr.closest_line_point[0]),
                        closest_line_point_y=float(dr.closest_line_point[1]),
                        closest_line_point_z=float(dr.closest_line_point[2]),
                        closest_tree_point_x=float(dr.closest_tree_point[0]),
                        closest_tree_point_y=float(dr.closest_tree_point[1]),
                        closest_tree_point_z=float(dr.closest_tree_point[2]),
                        suggestion=dr.suggestion,
                    )
                    db.add(warning)
            except Exception as e:
                processing_warnings.append(f"保存预警数据失败: {e}")

        try:
            history_saved = save_growth_history_for_inspection(inspection_id, db)
            if history_saved > 0:
                processing_warnings.append(f"已保存{history_saved}条树木生长历史记录")
        except Exception as e:
            processing_warnings.append(f"保存生长历史失败: {e}")

        if processing_warnings:
            record.status = "completed_with_warnings"
            record.remark = f"处理完成，有{len(processing_warnings)}条警告: {'; '.join(processing_warnings[:3])}"
        else:
            record.status = "completed"

        record.filtered_points = int(filter_stats.get("kept_points", 0))
        record.warning_count = warning_count
        if denoise_stats and "aggregated_noise_reduction" in denoise_stats:
            record.remark = (record.remark or "") + f" 降噪率: {denoise_stats['aggregated_noise_reduction']*100:.1f}%"

        db.commit()
        db.refresh(record)

        return {
            "message": "处理完成" + ("（含警告）" if processing_warnings else ""),
            "inspection_id": inspection_id,
            "status": record.status,
            "warnings": processing_warnings,
            "statistics": {
                "filter": filter_stats,
                "denoise": denoise_stats,
                "summary_report": summary_report,
            },
            "line_count": len(line_clusters),
            "tree_cluster_count": len(tree_clusters),
            "warning_count": warning_count,
        }

    except Exception as e:
        import traceback
        error_detail = f"{type(e).__name__}: {str(e)}"
        record.status = "failed"
        record.remark = error_detail
        db.commit()
        raise HTTPException(
            status_code=500,
            detail=f"处理失败: {error_detail}",
        )


@router.get("/list", response_model=List[schemas.InspectionRecordSchema])
def list_inspections(
    skip: int = Query(0, ge=0),
    limit: int = Query(50, ge=1, le=200),
    status: Optional[str] = None,
    line_name: Optional[str] = None,
    db: Session = Depends(get_db),
):
    query = db.query(models.InspectionRecord)

    if status:
        query = query.filter(models.InspectionRecord.status == status)
    if line_name:
        query = query.filter(models.InspectionRecord.line_name.contains(line_name))

    records = query.order_by(
        models.InspectionRecord.inspection_time.desc()
    ).offset(skip).limit(limit).all()

    return records


@router.get("/{inspection_id}", response_model=dict)
def get_inspection_detail(inspection_id: int, db: Session = Depends(get_db)):
    record = db.query(models.InspectionRecord).filter(
        models.InspectionRecord.id == inspection_id
    ).first()

    if not record:
        raise HTTPException(status_code=404, detail="巡检记录不存在")

    power_lines = db.query(models.PowerLine).filter(
        models.PowerLine.inspection_id == inspection_id
    ).all()

    tree_clusters = db.query(models.TreeCluster).filter(
        models.TreeCluster.inspection_id == inspection_id
    ).all()

    warnings = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.inspection_id == inspection_id
    ).all()

    return {
        "record": {
            "id": record.id,
            "task_name": record.task_name,
            "line_name": record.line_name,
            "tower_range": record.tower_range,
            "drone_id": record.drone_id,
            "inspection_time": record.inspection_time,
            "status": record.status,
            "weather": record.weather,
            "temperature": record.temperature,
            "total_points": record.total_points,
            "filtered_points": record.filtered_points,
            "warning_count": record.warning_count,
            "remark": record.remark,
        },
        "power_lines": [
            {
                "id": pl.id,
                "phase": pl.line_phase,
                "voltage_level": pl.voltage_level,
                "point_count": pl.point_count,
                "min_height": pl.min_height,
                "max_height": pl.max_height,
                "avg_height": pl.avg_height,
            }
            for pl in power_lines
        ],
        "tree_clusters": [
            {
                "id": tc.id,
                "cluster_id": tc.cluster_id,
                "point_count": tc.point_count,
                "center_x": tc.center_x,
                "center_y": tc.center_y,
                "top_z": tc.top_z,
                "base_z": tc.base_z,
                "tree_height": tc.tree_height,
                "crown_radius": tc.crown_radius,
            }
            for tc in tree_clusters
        ],
        "warnings": [
            {
                "id": w.id,
                "warning_level": w.warning_level,
                "warning_type": w.warning_type,
                "power_line_phase": w.power_line_phase,
                "tree_cluster_id": w.tree_cluster_id,
                "clearance_distance": w.clearance_distance,
                "safety_threshold": w.safety_threshold,
                "margin": w.margin,
                "is_handled": w.is_handled,
                "suggestion": w.suggestion,
                "created_at": w.created_at,
            }
            for w in warnings
        ],
    }


@router.get("/{inspection_id}/visualization", response_model=dict)
def get_visualization_data(inspection_id: int, db: Session = Depends(get_db)):
    record = db.query(models.InspectionRecord).filter(
        models.InspectionRecord.id == inspection_id
    ).first()

    if not record:
        raise HTTPException(status_code=404, detail="巡检记录不存在")

    power_lines = db.query(models.PowerLine).filter(
        models.PowerLine.inspection_id == inspection_id
    ).all()

    tree_clusters = db.query(models.TreeCluster).filter(
        models.TreeCluster.inspection_id == inspection_id
    ).all()

    warnings = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.inspection_id == inspection_id
    ).all()

    line_data = []
    all_x, all_y, all_z = [], [], []

    for pl in power_lines:
        points = db.query(models.PowerLinePoint).filter(
            models.PowerLinePoint.line_id == pl.id
        ).order_by(models.PowerLinePoint.sequence).all()

        coords = [[pt.x, pt.y, pt.z] for pt in points]
        for c in coords:
            all_x.append(c[0])
            all_y.append(c[1])
            all_z.append(c[2])

        line_data.append({
            "id": pl.id,
            "phase": pl.line_phase,
            "voltage_level": pl.voltage_level,
            "points": coords,
            "avg_height": pl.avg_height,
        })

    tree_data = []
    for tc in tree_clusters:
        points = db.query(models.TreePoint).filter(
            models.TreePoint.cluster_id == tc.id
        ).all()

        coords = [[pt.x, pt.y, pt.z] for pt in points]
        for c in coords:
            all_x.append(c[0])
            all_y.append(c[1])
            all_z.append(c[2])

        tree_data.append({
            "id": tc.id,
            "cluster_id": tc.cluster_id,
            "tree_height": tc.tree_height,
            "crown_radius": tc.crown_radius,
            "center": [tc.center_x, tc.center_y, tc.top_z],
            "points": coords,
        })

    warning_data = []
    for w in warnings:
        warning_data.append({
            "id": w.id,
            "warning_level": w.warning_level,
            "warning_type": w.warning_type,
            "power_line_phase": w.power_line_phase,
            "tree_cluster_id": w.tree_cluster_id,
            "clearance_distance": w.clearance_distance,
            "safety_threshold": w.safety_threshold,
            "margin": w.margin,
            "is_handled": w.is_handled,
            "suggestion": w.suggestion,
            "closest_line_point": [
                w.closest_line_point_x,
                w.closest_line_point_y,
                w.closest_line_point_z,
            ],
            "closest_tree_point": [
                w.closest_tree_point_x,
                w.closest_tree_point_y,
                w.closest_tree_point_z,
            ],
        })

    if all_x:
        bounds = {
            "x_min": min(all_x),
            "x_max": max(all_x),
            "y_min": min(all_y),
            "y_max": max(all_y),
            "z_min": min(all_z),
            "z_max": max(all_z),
        }
    else:
        bounds = {"x_min": 0, "x_max": 100, "y_min": 0, "y_max": 100, "z_min": 0, "z_max": 50}

    future_predictions = []
    try:
        from backend.routers.tree_growth_router import get_all_tree_predictions_for_inspection
        pred_result = get_all_tree_predictions_for_inspection(inspection_id, db)
        future_predictions = pred_result.get("predictions", [])
        future_danger_count = pred_result.get("future_danger_count", 0)
    except Exception as e:
        logger = __import__("logging").getLogger(__name__)
        logger.warning(f"获取生长预测失败，可视化降级: {e}")
        future_predictions = []
        future_danger_count = 0

    extended_tree_data = []
    for i, tc in enumerate(tree_clusters):
        td = tree_data[i] if i < len(tree_data) else {}
        pred_match = None
        for fp in future_predictions:
            if fp.get("tree_cluster_id") == tc.id:
                pred_match = fp
                break
        if pred_match:
            td["prediction"] = {
                "current_height": pred_match["current_height"],
                "predicted_3m": pred_match["predicted_3m"],
                "predicted_6m": pred_match["predicted_6m"],
                "predicted_12m": pred_match["predicted_12m"],
                "avg_growth_rate": pred_match["avg_growth_rate"],
                "monthly_growth_rate": pred_match["monthly_growth_rate"],
                "is_future_dangerous": pred_match["is_future_dangerous"],
                "future_predictions": pred_match.get("future_predictions", []),
                "suggestion": pred_match.get("suggestion"),
            }
        extended_tree_data.append(td)

    result = {
        "inspection_id": inspection_id,
        "task_name": record.task_name,
        "line_name": record.line_name,
        "power_lines": line_data,
        "tree_clusters": extended_tree_data,
        "warnings": warning_data,
        "future_predictions": future_predictions,
        "bounds": bounds,
        "statistics": {
            "total_points": record.total_points,
            "filtered_points": record.filtered_points,
            "line_count": len(line_data),
            "tree_count": len(extended_tree_data),
            "severe_count": sum(1 for w in warnings if w.warning_level == "severe"),
            "danger_count": sum(1 for w in warnings if w.warning_level == "danger"),
            "caution_count": sum(1 for w in warnings if w.warning_level == "caution"),
            "future_danger_count": future_danger_count,
        },
    }
    return _convert_numpy_to_native(result)


@router.post("/generate-mock", response_model=dict)
def generate_mock_inspection(
    num_trees: int = Query(5, ge=1, le=20),
    dangerous_tree_count: int = Query(1, ge=0, le=5),
    db: Session = Depends(get_db),
):
    generator = MockInspectionDataGenerator(seed=42)
    mock_data = generator.generate_complete_dataset(
        num_trees=num_trees,
        dangerous_tree_count=dangerous_tree_count,
    )

    record = models.InspectionRecord(
        task_name=mock_data["task_name"],
        line_name=mock_data["line_name"],
        tower_range=mock_data["tower_range"],
        drone_id=mock_data["drone_id"],
        weather=mock_data["weather"],
        temperature=mock_data["temperature"],
        status="pending",
        total_points=len(mock_data["raw_point_cloud"]),
    )
    db.add(record)
    db.flush()

    import os, json
    raw_data_dir = "backend/data/raw"
    os.makedirs(raw_data_dir, exist_ok=True)
    raw_file_path = os.path.join(raw_data_dir, f"inspection_{record.id}_raw.json")
    with open(raw_file_path, "w") as f:
        json.dump({
            "point_cloud": mock_data["raw_point_cloud"],
            "infrared_matrix": mock_data["infrared_image_matrix"],
        }, f)

    db.commit()
    db.refresh(record)

    return {
        "message": "模拟数据生成成功",
        "inspection_id": record.id,
        "task_name": record.task_name,
        "total_points": record.total_points,
        "metadata": mock_data["_metadata"],
        "next_steps": [
            f"POST /api/inspection/{record.id}/process 处理数据",
            f"GET  /api/inspection/{record.id} 查看详情",
            f"GET  /api/inspection/{record.id}/visualization 获取可视化数据",
        ],
    }


@router.get("/thresholds/all", response_model=List[schemas.SafetyThresholds])
def get_safety_thresholds():
    return get_available_safety_thresholds()
