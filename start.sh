#!/bin/bash

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "=========================================="
echo "  国家电网输电线路无人机巡检系统"
echo "  树线矛盾检测 - 启动脚本"
echo "=========================================="
echo ""

if [ ! -d "venv" ]; then
    echo "[1/4] 创建Python虚拟环境..."
    python3 -m venv venv
    if [ $? -ne 0 ]; then
        echo "错误: 创建虚拟环境失败，请检查Python3是否可用"
        exit 1
    fi
    echo "✓ 虚拟环境创建成功"
else
    echo "[1/4] 检测到已有虚拟环境，跳过创建"
fi

echo ""
echo "[2/4] 激活虚拟环境并安装依赖..."
source venv/bin/activate

pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "错误: 依赖安装失败"
    exit 1
fi
echo "✓ 依赖安装完成"

echo ""
echo "[3/4] 创建必要目录..."
mkdir -p backend/data/raw
mkdir -p backend/data
echo "✓ 目录创建完成"

echo ""
echo "[4/4] 启动后端服务..."
echo "  服务地址:  http://localhost:8000"
echo "  API文档:   http://localhost:8000/api/docs"
echo "  前端页面:  http://localhost:8000/"
echo ""
echo "  停止服务:  Ctrl+C"
echo ""
echo "=========================================="
echo ""

export PYTHONPATH="$PROJECT_DIR"
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
