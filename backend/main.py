from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import os

from backend.core.database import engine, Base
from backend.models import models
from backend.routers.inspection_router import router as inspection_router
from backend.routers.warning_router import router as warning_router
from backend.routers.tree_growth_router import router as tree_growth_router

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="国家电网输电线路无人机巡检系统",
    description="基于红外激光点云的树线矛盾检测与三维净空距离计算系统",
    version="1.0.0",
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(inspection_router)
app.include_router(warning_router)
app.include_router(tree_growth_router)

frontend_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/static", StaticFiles(directory=frontend_dir), name="static")

    @app.get("/", response_class=FileResponse)
    async def serve_index():
        index_path = os.path.join(frontend_dir, "index.html")
        return FileResponse(index_path)


@app.get("/api/health")
async def health_check():
    return {
        "status": "ok",
        "service": "输电线路无人机巡检系统",
        "version": "1.0.0",
        "database": "SQLite",
    }


@app.get("/api/system-info")
async def system_info():
    import numpy as np
    import pandas as pd
    import sqlalchemy

    return {
        "service_name": "国家电网输电线路无人机巡检系统 - 树线矛盾检测",
        "core_functions": [
            "红外图像多模块降噪（中值滤波+高斯滤波+自适应阈值）",
            "点云滤波（统计离群点/杂草过滤/飞鸟小聚类剔除）",
            "高压线点云提取（线性度分析+相位分类）",
            "树木点云聚类分析（DBSCAN聚类+参数统计）",
            "三维净空距离计算（点云最近距离采样）",
            "安全预警分级（严重/危险/注意/正常四级）",
            "ECharts 3D立体可视化",
        ],
        "tech_stack": {
            "backend": "Python FastAPI",
            "numerical_computing": f"NumPy {np.__version__}",
            "data_processing": f"Pandas {pd.__version__}",
            "database": f"SQLite / SQLAlchemy {sqlalchemy.__version__}",
            "visualization": "ECharts 3D (GL)",
        },
    }
