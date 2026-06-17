from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime


class PowerLinePointSchema(BaseModel):
    x: float
    y: float
    z: float
    sequence: Optional[int] = None


class TreePointSchema(BaseModel):
    x: float
    y: float
    z: float


class PointCloudUpload(BaseModel):
    task_name: str = Field(..., description="巡检任务名称")
    line_name: str = Field(..., description="线路名称")
    tower_range: Optional[str] = Field(None, description="杆塔范围")
    drone_id: Optional[str] = Field(None, description="无人机编号")
    weather: Optional[str] = Field(None, description="天气情况")
    temperature: Optional[float] = Field(None, description="温度")
    infrared_image_matrix: Optional[List[List[float]]] = Field(None, description="红外图像矩阵")
    raw_point_cloud: List[dict] = Field(..., description="原始点云数据，包含x,y,z,intensity,classification等字段")


class ProcessingConfig(BaseModel):
    denoise_strength: float = Field(default=1.0, ge=0.1, le=3.0, description="降噪强度")
    min_tree_height: float = Field(default=2.0, ge=0.5, description="最小树木高度(m)")
    max_weed_height: float = Field(default=1.5, ge=0.1, description="杂草最大高度(m)")
    bird_filter_radius: float = Field(default=0.5, ge=0.1, description="飞鸟滤波半径(m)")
    min_bird_cluster: int = Field(default=3, ge=1, description="最小飞鸟聚类点数")
    voltage_level: str = Field(default="220kV", description="电压等级")
    custom_safety_distance: Optional[float] = Field(None, ge=0.1, description="自定义安全距离(m)")


class SafetyWarningSchema(BaseModel):
    id: int
    inspection_id: int
    warning_level: str
    warning_type: str
    power_line_phase: Optional[str] = None
    tree_cluster_id: Optional[int] = None
    clearance_distance: Optional[float] = None
    safety_threshold: Optional[float] = None
    margin: Optional[float] = None
    closest_line_point: Optional[dict] = None
    closest_tree_point: Optional[dict] = None
    is_handled: bool
    suggestion: Optional[str] = None
    created_at: datetime

    class Config:
        from_attributes = True


class InspectionRecordSchema(BaseModel):
    id: int
    task_name: str
    line_name: str
    tower_range: Optional[str] = None
    drone_id: Optional[str] = None
    inspection_time: datetime
    status: str
    total_points: int
    filtered_points: int
    warning_count: int
    remark: Optional[str] = None

    class Config:
        from_attributes = True


class InspectionDetailSchema(InspectionRecordSchema):
    power_lines: List[dict] = []
    tree_clusters: List[dict] = []
    warnings: List[SafetyWarningSchema] = []


class Visualization3DData(BaseModel):
    inspection_id: int
    power_lines: List[dict]
    tree_clusters: List[dict]
    warnings: List[dict]
    bounds: dict


class WarningHandleRequest(BaseModel):
    handler: str = Field(..., description="处理人")
    remark: Optional[str] = Field(None, description="处理备注")


class SafetyThresholds(BaseModel):
    voltage_level: str
    threshold_vertical: float
    threshold_horizontal: float
    threshold_3d: float
    description: str
