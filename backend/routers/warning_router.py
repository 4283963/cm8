from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from typing import List, Optional
from datetime import datetime

from backend.core.database import get_db
from backend.models import models
from backend.schemas import schemas

router = APIRouter(prefix="/api/warnings", tags=["安全预警"])


@router.get("/list", response_model=List[dict])
def list_warnings(
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=500),
    warning_level: Optional[str] = None,
    is_handled: Optional[bool] = None,
    inspection_id: Optional[int] = None,
    db: Session = Depends(get_db),
):
    query = db.query(models.SafetyWarning)

    if warning_level:
        query = query.filter(models.SafetyWarning.warning_level == warning_level)
    if is_handled is not None:
        query = query.filter(models.SafetyWarning.is_handled == is_handled)
    if inspection_id:
        query = query.filter(models.SafetyWarning.inspection_id == inspection_id)

    warnings = query.order_by(
        models.SafetyWarning.created_at.desc()
    ).offset(skip).limit(limit).all()

    result = []
    for w in warnings:
        record = db.query(models.InspectionRecord).filter(
            models.InspectionRecord.id == w.inspection_id
        ).first()

        result.append({
            "id": w.id,
            "inspection_id": w.inspection_id,
            "task_name": record.task_name if record else "",
            "line_name": record.line_name if record else "",
            "warning_level": w.warning_level,
            "warning_type": w.warning_type,
            "power_line_phase": w.power_line_phase,
            "tree_cluster_id": w.tree_cluster_id,
            "clearance_distance": w.clearance_distance,
            "safety_threshold": w.safety_threshold,
            "margin": w.margin,
            "is_handled": w.is_handled,
            "handler": w.handler,
            "handled_time": w.handled_time,
            "suggestion": w.suggestion,
            "created_at": w.created_at,
        })

    return result


@router.get("/{warning_id}", response_model=dict)
def get_warning_detail(warning_id: int, db: Session = Depends(get_db)):
    warning = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.id == warning_id
    ).first()

    if not warning:
        raise HTTPException(status_code=404, detail="预警记录不存在")

    record = db.query(models.InspectionRecord).filter(
        models.InspectionRecord.id == warning.inspection_id
    ).first()

    level_order = {"severe": 0, "danger": 1, "caution": 2, "normal": 3}
    near_warnings = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.inspection_id == warning.inspection_id,
        models.SafetyWarning.id != warning_id,
    ).all()
    near_warnings.sort(key=lambda w: level_order.get(w.warning_level, 99))

    return {
        "warning": {
            "id": warning.id,
            "inspection_id": warning.inspection_id,
            "task_name": record.task_name if record else "",
            "line_name": record.line_name if record else "",
            "tower_range": record.tower_range if record else "",
            "warning_level": warning.warning_level,
            "warning_type": warning.warning_type,
            "power_line_phase": warning.power_line_phase,
            "tree_cluster_id": warning.tree_cluster_id,
            "clearance_distance": warning.clearance_distance,
            "safety_threshold": warning.safety_threshold,
            "margin": warning.margin,
            "closest_line_point": [
                warning.closest_line_point_x,
                warning.closest_line_point_y,
                warning.closest_line_point_z,
            ],
            "closest_tree_point": [
                warning.closest_tree_point_x,
                warning.closest_tree_point_y,
                warning.closest_tree_point_z,
            ],
            "is_handled": warning.is_handled,
            "handler": warning.handler,
            "handled_time": warning.handled_time,
            "suggestion": warning.suggestion,
            "created_at": warning.created_at,
        },
        "related_warnings_count": len(near_warnings),
        "related_warnings": [
            {
                "id": w.id,
                "warning_level": w.warning_level,
                "power_line_phase": w.power_line_phase,
                "clearance_distance": w.clearance_distance,
            }
            for w in near_warnings[:10]
        ],
    }


@router.post("/{warning_id}/handle", response_model=dict)
def handle_warning(
    warning_id: int,
    request: schemas.WarningHandleRequest,
    db: Session = Depends(get_db),
):
    warning = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.id == warning_id
    ).first()

    if not warning:
        raise HTTPException(status_code=404, detail="预警记录不存在")

    warning.is_handled = True
    warning.handler = request.handler
    warning.handled_time = datetime.utcnow()
    if request.remark:
        warning.suggestion = (warning.suggestion or "") + f"\n处理备注: {request.remark}"

    db.commit()
    db.refresh(warning)

    return {
        "message": "预警已标记为已处理",
        "warning_id": warning_id,
        "handler": warning.handler,
        "handled_time": warning.handled_time,
    }


@router.get("/statistics/summary", response_model=dict)
def get_warning_statistics(db: Session = Depends(get_db)):
    total = db.query(models.SafetyWarning).count()

    severe_count = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.warning_level == "severe"
    ).count()
    danger_count = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.warning_level == "danger"
    ).count()
    caution_count = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.warning_level == "caution"
    ).count()
    normal_count = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.warning_level == "normal"
    ).count()

    handled_count = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.is_handled == True
    ).count()
    pending_count = total - handled_count

    recent_7_days = db.query(models.SafetyWarning).filter(
        models.SafetyWarning.created_at >= datetime.utcnow().timestamp() - 7 * 86400
    ).count()

    from sqlalchemy import func
    line_stats = db.query(
        models.InspectionRecord.line_name,
        func.count(models.SafetyWarning.id).label("count"),
    ).join(
        models.SafetyWarning,
        models.SafetyWarning.inspection_id == models.InspectionRecord.id
    ).group_by(
        models.InspectionRecord.line_name
    ).order_by(
        func.count(models.SafetyWarning.id).desc()
    ).limit(10).all()

    return {
        "total_warnings": total,
        "by_level": {
            "severe": severe_count,
            "danger": danger_count,
            "caution": caution_count,
            "normal": normal_count,
        },
        "by_status": {
            "handled": handled_count,
            "pending": pending_count,
            "handle_rate": round(handled_count / total * 100, 1) if total > 0 else 0,
        },
        "recent_7_days": recent_7_days,
        "top_lines": [
            {"line_name": ls[0], "warning_count": ls[1]}
            for ls in line_stats
        ],
    }
