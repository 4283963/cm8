from sqlalchemy import Column, Integer, String, Float, DateTime, ForeignKey, Text, Boolean
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func
from backend.core.database import Base


class InspectionRecord(Base):
    __tablename__ = "inspection_records"

    id = Column(Integer, primary_key=True, index=True)
    task_name = Column(String(200), nullable=False, comment="巡检任务名称")
    line_name = Column(String(100), nullable=False, comment="线路名称")
    tower_range = Column(String(100), comment="杆塔范围")
    drone_id = Column(String(50), comment="无人机编号")
    inspection_time = Column(DateTime(timezone=True), server_default=func.now(), comment="巡检时间")
    status = Column(String(20), default="pending", comment="状态：pending/processing/completed/failed")
    weather = Column(String(50), comment="天气情况")
    temperature = Column(Float, comment="温度(℃)")
    total_points = Column(Integer, default=0, comment="总点云数")
    filtered_points = Column(Integer, default=0, comment="过滤后点云数")
    warning_count = Column(Integer, default=0, comment="预警数量")
    remark = Column(Text, comment="备注")

    power_lines = relationship("PowerLine", back_populates="inspection", cascade="all, delete-orphan")
    tree_clusters = relationship("TreeCluster", back_populates="inspection", cascade="all, delete-orphan")
    warnings = relationship("SafetyWarning", back_populates="inspection", cascade="all, delete-orphan")


class PowerLine(Base):
    __tablename__ = "power_lines"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspection_records.id"), nullable=False)
    line_phase = Column(String(20), comment="相别：A/B/C相")
    voltage_level = Column(String(20), comment="电压等级：110kV/220kV/500kV等")
    point_count = Column(Integer, default=0, comment="该相线点云数量")
    min_height = Column(Float, comment="最低高度(m)")
    max_height = Column(Float, comment="最高高度(m)")
    avg_height = Column(Float, comment="平均高度(m)")

    inspection = relationship("InspectionRecord", back_populates="power_lines")
    line_points = relationship("PowerLinePoint", back_populates="power_line", cascade="all, delete-orphan")


class PowerLinePoint(Base):
    __tablename__ = "power_line_points"

    id = Column(Integer, primary_key=True, index=True)
    line_id = Column(Integer, ForeignKey("power_lines.id"), nullable=False)
    x = Column(Float, nullable=False, comment="X坐标(m)")
    y = Column(Float, nullable=False, comment="Y坐标(m)")
    z = Column(Float, nullable=False, comment="Z坐标(m)")
    sequence = Column(Integer, comment="点序列索引")

    power_line = relationship("PowerLine", back_populates="line_points")


class TreeCluster(Base):
    __tablename__ = "tree_clusters"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspection_records.id"), nullable=False)
    cluster_id = Column(Integer, comment="聚类编号")
    tree_global_id = Column(String(100), comment="树木全局唯一标识（跨巡检匹配用，基于位置和特征）")
    point_count = Column(Integer, default=0, comment="该树木点云数量")
    center_x = Column(Float, comment="中心点X坐标(m)")
    center_y = Column(Float, comment="中心点Y坐标(m)")
    top_z = Column(Float, comment="树梢高度(m)")
    base_z = Column(Float, comment="树基高度(m)")
    tree_height = Column(Float, comment="树木高度(m)")
    crown_radius = Column(Float, comment="树冠半径(m)")
    species = Column(String(50), comment="树种（推断）")
    avg_growth_rate = Column(Float, comment="估算年均生长速度(m/年)")
    predicted_height_3m = Column(Float, comment="预测3个月后高度(m)")
    predicted_height_6m = Column(Float, comment="预测6个月后高度(m)")
    predicted_clearance_3m = Column(Float, comment="预测3个月后净空距离(m)")
    predicted_clearance_6m = Column(Float, comment="预测6个月后净空距离(m)")
    is_future_dangerous = Column(Boolean, default=False, comment="是否未来有风险")
    risk_progression_months = Column(Integer, comment="预计多少个月后到达危险阈值")

    inspection = relationship("InspectionRecord", back_populates="tree_clusters")
    tree_points = relationship("TreePoint", back_populates="tree_cluster", cascade="all, delete-orphan")
    growth_history = relationship("TreeGrowthHistory", back_populates="tree_cluster", cascade="all, delete-orphan")


class TreePoint(Base):
    __tablename__ = "tree_points"

    id = Column(Integer, primary_key=True, index=True)
    cluster_id = Column(Integer, ForeignKey("tree_clusters.id"), nullable=False)
    x = Column(Float, nullable=False, comment="X坐标(m)")
    y = Column(Float, nullable=False, comment="Y坐标(m)")
    z = Column(Float, nullable=False, comment="Z坐标(m)")

    tree_cluster = relationship("TreeCluster", back_populates="tree_points")


class TreeGrowthHistory(Base):
    __tablename__ = "tree_growth_history"

    id = Column(Integer, primary_key=True, index=True)
    tree_global_id = Column(String(100), index=True, comment="树木全局唯一标识")
    tree_cluster_id = Column(Integer, ForeignKey("tree_clusters.id"), comment="关联的树木聚类ID")
    inspection_id = Column(Integer, ForeignKey("inspection_records.id"), comment="关联巡检记录ID")
    inspection_date = Column(DateTime(timezone=True), comment="巡检日期")
    tree_height = Column(Float, comment="树木高度(m)")
    top_z = Column(Float, comment="树梢高度(m)")
    base_z = Column(Float, comment="树基高度(m)")
    crown_radius = Column(Float, comment="树冠半径(m)")
    center_x = Column(Float, comment="中心点X坐标(m)")
    center_y = Column(Float, comment="中心点Y坐标(m)")
    clearance_distance = Column(Float, comment="当时的净空距离(m)")
    weather = Column(String(50), comment="当时天气")
    temperature = Column(Float, comment="当时温度(℃)")
    note = Column(Text, comment="备注")
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    tree_cluster = relationship("TreeCluster", back_populates="growth_history")


class SafetyWarning(Base):
    __tablename__ = "safety_warnings"

    id = Column(Integer, primary_key=True, index=True)
    inspection_id = Column(Integer, ForeignKey("inspection_records.id"), nullable=False)
    warning_level = Column(String(20), nullable=False, comment="预警等级：normal/caution/danger/severe")
    warning_type = Column(String(50), comment="预警类型：树线距离不足/树木倾倒风险等")
    power_line_phase = Column(String(20), comment="涉及相别")
    tree_cluster_id = Column(Integer, comment="涉及树木聚类")
    clearance_distance = Column(Float, comment="三维净空距离(m)")
    safety_threshold = Column(Float, comment="安全距离阈值(m)")
    margin = Column(Float, comment="距离裕度(m)")
    closest_line_point_x = Column(Float, comment="电线最近点X")
    closest_line_point_y = Column(Float, comment="电线最近点Y")
    closest_line_point_z = Column(Float, comment="电线最近点Z")
    closest_tree_point_x = Column(Float, comment="树木最近点X")
    closest_tree_point_y = Column(Float, comment="树木最近点Y")
    closest_tree_point_z = Column(Float, comment="树木最近点Z")
    location_lng = Column(Float, comment="位置经度")
    location_lat = Column(Float, comment="位置纬度")
    is_handled = Column(Boolean, default=False, comment="是否已处理")
    handled_time = Column(DateTime(timezone=True), comment="处理时间")
    handler = Column(String(50), comment="处理人")
    suggestion = Column(Text, comment="处置建议")
    created_at = Column(DateTime(timezone=True), server_default=func.now())

    inspection = relationship("InspectionRecord", back_populates="warnings")
