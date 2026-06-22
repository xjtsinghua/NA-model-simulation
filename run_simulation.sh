#!/bin/bash
# 并行仿真运行脚本

# 进入脚本目录
cd "$(dirname "$0")"

echo "=========================================="
echo "  并行仿真系统"
echo "=========================================="

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "错误: 未找到python3"
    exit 1
fi

# 安装依赖（如果需要）
if [ -f "requirements.txt" ]; then
    echo "安装依赖..."
    pip install -r requirements.txt
fi

# 运行仿真
echo ""
echo "启动仿真..."
python3 simulation_main.py "$@"

echo ""
echo "仿真完成！"