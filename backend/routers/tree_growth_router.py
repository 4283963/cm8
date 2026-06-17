"""
树木生长预测 API 路由
- 查询树木生长历史
- 执行生长预测（多项式拟合）
- 可视化接口扩展，增加未来危险交点数据
"""
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List, Dict, Optional
from datetime import datetime, timedelta
import logging
import numpy as np

from backend.core.database import get_db
from backend.models import models
from backend.algorithms.tree_growth_predictor import (
    TreeGrowthPredictor,
    GrowthPrediction,
    match_trees_across_inspections,
)
from backend.algorithms.distance_calculator import (
    ClearanceDistanceCalculator,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/tree-growth", tags=["树木生长预测"])


def _convert_numpy_to_native(obj):
    if isinstance(obj, dict):
        return {k: _convert_numpy_to_native(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_convert_numpy_to_native(item) for item in obj]
    elif isinstance(obj, tuple):
        return tuple(_convert_numpy_to_native(item) for item in obj)
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, (np.bool_,)):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj


@router.get("/{tree_global_id}/history", response_model=dict)
def get_tree_growth_history(
    tree_global_id: str,
    db: Session = Depends(get_db),
):
    history = db.query(models.TreeGrowthHistory).filter(
        models.TreeGrowthHistory.tree_global_id == tree_global_id
    ).order_by(models.TreeGrowthHistory.inspection_date.asc()).all()

    if not history:
        return {
            "tree_global_id": tree_global_id,
            "history_count": 0,
            "records": [],
            "message": "未找到生长历史记录",
        }

    records = []
    for h in history:
        records.append({
            "id": h.id,
            "tree_global_id": h.tree_global_id,
            "tree_cluster_id": h.tree_cluster_id,
            "inspection_id": h.inspection_id,
            "inspection_date": h.inspection_date.isoformat() if h.inspection_date else None,
            "tree_height": h.tree_height,
            "top_z": h.top_z,
            "base_z": h.base_z,
            "crown_radius": h.crown_radius,
            "center_x": h.center_x,
            "center_y": h.center_y,
            "clearance_distance": h.clearance_distance,
            "weather": h.weather,
            "temperature": h.temperature,
            "note": h.note,
        })

    heights = [r["tree_height"] for r in records if r["tree_height"]]
    dates = [r["inspection_date"] for r in records if r["tree_height"]]

    stats = {}
    if len(heights) >= 2:
        first_h = heights[0]
        last_h = heights[-1]
        if len(dates) >= 2:
            import pandas as pd
            try:
                d1 = pd.to_datetime(dates[0])
                d2 = pd.to_datetime(dates[-1])
                months_diff = (d2.year - d1.year) * 12 + (d2.month - d1.month)
                if months_diff > 0:
                    yearly_growth = (last_h - first_h) / months_diff * 12
                    stats["estimated_yearly_growth"] = round(float(yearly_growth), 4)
                    stats["growth_period_months"] = months_diff
            except Exception:
                pass

        stats["height_min"] = round(float(min(heights)), 3)
        stats["height_max"] = round(float(max(heights)), 3)
        stats["height_change"] = round(float(last_h - first_h), 3)

    return {
        "tree_global_id": tree_global_id,
        "history_count": len(history),
        "records": records,
        "statistics": stats,
    }


@router.post("/{tree_global_id}/predict", response_model=dict)
def predict_tree_growth(
    tree_global_id: str,
    db: Session = Depends(get_db),
):
    history_resp = get_tree_growth_history(tree_global_id, db)
    records = history_resp.get("records", [])

    if not records:
        raise HTTPException(status_code=404, detail="该树木无历史数据，无法预测")

    predictor = TreeGrowthPredictor(polynomial_degree=2)
    prediction = predictor.predict(records, future_months_list=[3, 6, 12])

    if prediction is None:
        raise HTTPException(status_code=400, detail="历史数据不足以进行预测")

    result = {
        "tree_global_id": tree_global_id,
        "current_height": prediction.current_height,
        "predictions": {
            "3_months": prediction.predicted_height_3m,
            "6_months": prediction.predicted_height_6m,
            "12_months": prediction.predicted_height_12m,
        },
        "growth_rate": {
            "yearly": prediction.avg_growth_rate,
            "monthly": prediction.monthly_growth_rate,
        },
        "model": {
            "polynomial_degree": prediction.polynomial_degree,
            "r_squared": prediction.r_squared,
            "history_points_used": prediction.history_count,
        },
        "full_predictions": prediction.predictions,
    }
    return _convert_numpy_to_native(result)


@router.get("/inspection/{inspection_id}/all-predictions", response_model=dict)
def get_all_tree_predictions_for_inspection(
    inspection_id: int,
    db: Session = Depends(get_db),
):
    record = db.query(models.InspectionRecord).filter(
        models.InspectionRecord.id == inspection_id
    ).first()
    if not record:
        raise HTTPException(status_code=404, detail="巡检记录不存在")

    tree_clusters = db.query(models.TreeCluster).filter(
        models.TreeCluster.inspection_id == inspection_id
    ).all()

    if not tree_clusters:
        return {
            "inspection_id": inspection_id,
            "tree_count": 0,
            "predictions": [],
            "future_danger_count": 0,
            "statistics": {},
        }

    power_lines = db.query(models.PowerLine).filter(
        models.PowerLine.inspection_id == inspection_id
    ).all()
    line_clusters_data = []
    for pl in power_lines:
        pts = db.query(models.PowerLinePoint).filter(
            models.PowerLinePoint.line_id == pl.id
        ).order_by(models.PowerLinePoint.sequence).all()
        line_clusters_data.append({
            "phase": pl.line_phase,
            "avg_height": pl.avg_height,
            "points": np.array([[p.x, p.y, p.z] for p in pts]),
        })

    predictor = TreeGrowthPredictor()
    voltage_level = power_lines[0].voltage_level if power_lines else "220kV"
    calculator = ClearanceDistanceCalculator(voltage_level=voltage_level)

    predictions = []
    future_danger_count = 0

    for tc in tree_clusters:
        tree_global_id = tc.tree_global_id or predictor.generate_tree_global_id(
            tc.center_x or 0, tc.center_y or 0, tc.base_z or 0, record.line_name or ""
        )

        history_data = db.query(models.TreeGrowthHistory).filter(
            models.TreeGrowthHistory.tree_global_id == tree_global_id
        ).order_by(models.TreeGrowthHistory.inspection_date.asc()).all()

        history_records = []
        for h in history_data:
            history_records.append({
                "tree_global_id": h.tree_global_id,
                "inspection_date": h.inspection_date.isoformat() if h.inspection_date else None,
                "tree_height": h.tree_height,
                "top_z": h.top_z,
                "base_z": h.base_z,
                "crown_radius": h.crown_radius,
            })

        current_record = {
            "tree_global_id": tree_global_id,
            "inspection_date": record.inspection_time.isoformat() if record.inspection_time else None,
            "tree_height": tc.tree_height,
            "top_z": tc.top_z,
            "base_z": tc.base_z,
            "crown_radius": tc.crown_radius,
        }
        history_records.append(current_record)

        prediction = predictor.predict(history_records, future_months_list=[3, 6, 12])

        if prediction is None:
            continue

        tree_data = {
            "cluster_id": tc.id,
            "global_id": tree_global_id,
            "center_x": tc.center_x,
            "center_y": tc.center_y,
            "top_z": tc.top_z,
            "base_z": tc.base_z,
            "tree_height": tc.tree_height,
            "crown_radius": tc.crown_radius,
            "points": np.array([[p.x, p.y, p.z] for p in tc.tree_points]),
            "prediction": prediction,
        }

        distance_results = []
        future_preds = calculator.predict_future_distances(
            [tree_data], line_clusters_data, distance_results, {tc.id: prediction}
        )

        is_future_danger = any(
            fp.get("is_future_dangerous") for fp in future_preds
        )
        if is_future_danger:
            future_danger_count += 1

        predictions.append({
            "tree_cluster_id": tc.id,
            "tree_global_id": tree_global_id,
            "current_height": prediction.current_height,
            "predicted_3m": prediction.predicted_height_3m,
            "predicted_6m": prediction.predicted_height_6m,
            "predicted_12m": prediction.predicted_height_12m,
            "avg_growth_rate": prediction.avg_growth_rate,
            "monthly_growth_rate": prediction.monthly_growth_rate,
            "polynomial_degree": prediction.polynomial_degree,
            "r_squared": prediction.r_squared,
            "history_count": prediction.history_count,
            "is_future_dangerous": is_future_danger,
            "future_predictions": future_preds,
            "suggestion": future_preds[0].get("suggestion") if future_preds else None,
        })

        try:
            tc.avg_growth_rate = prediction.avg_growth_rate
            tc.predicted_height_3m = prediction.predicted_height_3m
            tc.predicted_height_6m = prediction.predicted_height_6m
            tc.is_future_dangerous = is_future_danger
            if future_preds:
                fp = future_preds[0]
                tc.risk_progression_months = fp.get("risk_progression_months")
                tc.predicted_clearance_3m = fp.get("future_3m", {}).get("predicted_clearance_3d")
                tc.predicted_clearance_6m = fp.get("future_6m", {}).get("predicted_clearance_3d")
            db.add(tc)
        except Exception as e:
            logger.warning(f"保存树木预测结果失败: {e}")
            db.rollback()

    try:
        db.commit()
    except Exception as e:
        logger.warning(f"批量提交预测结果失败: {e}")
        db.rollback()

    growth_rates = [p["avg_growth_rate"] for p in predictions if p["avg_growth_rate"]]
    stats = {
        "total_trees": len(predictions),
        "future_danger_count": future_danger_count,
        "avg_yearly_growth": round(float(np.mean(growth_rates)), 4) if growth_rates else 0,
        "max_yearly_growth": round(float(np.max(growth_rates)), 4) if growth_rates else 0,
    }

    result = {
        "inspection_id": inspection_id,
        "tree_count": len(predictions),
        "predictions": predictions,
        "future_danger_count": future_danger_count,
        "statistics": stats,
    }
    return _convert_numpy_to_native(result)


def save_growth_history_for_inspection(
    inspection_id: int,
    db: Session,
):
    """
    为指定巡检记录的所有树木，保存生长历史记录
    （在每次处理完巡检数据后调用）
    """
    record = db.query(models.InspectionRecord).filter(
        models.InspectionRecord.id == inspection_id
    ).first()
    if not record:
        return 0

    tree_clusters = db.query(models.TreeCluster).filter(
        models.TreeCluster.inspection_id == inspection_id
    ).all()

    predictor = TreeGrowthPredictor()
    saved_count = 0

    from backend.algorithms.distance_calculator import DistanceResult
    warnings = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.inspection_id == inspection_id
    ).all()

    for tc in tree_clusters:
        try:
            tree_global_id = tc.tree_global_id or predictor.generate_tree_global_id(
                tc.center_x or 0, tc.center_y or 0, tc.base_z or 0, record.line_name or ""
            )

            if not tc.tree_global_id:
                tc.tree_global_id = tree_global_id
                db.add(tc)

            clearance_dist = None
            for w in warnings:
                if w.tree_cluster_id and str(w.tree_cluster_id) == str(tc.id):
                    clearance_dist = w.clearance_distance
                    break

            history_entry = models.TreeGrowthHistory(
                tree_global_id=tree_global_id,
                tree_cluster_id=tc.id,
                inspection_id=inspection_id,
                inspection_date=record.inspection_time,
                tree_height=tc.tree_height,
                top_z=tc.top_z,
                base_z=tc.base_z,
                crown_radius=tc.crown_radius,
                center_x=tc.center_x,
                center_y=tc.center_y,
                clearance_distance=clearance_dist,
                weather=record.weather,
                temperature=record.temperature,
            )
            db.add(history_entry)
            saved_count += 1
        except Exception as e:
            logger.warning(f"保存树木#{tc.id}生长历史失败: {e}")
            continue

    try:
        db.commit()
    except Exception as e:
        logger.warning(f"保存生长历史批量提交失败: {e}")
        db.rollback()
        saved_count = 0

    return saved_count
