#!/bin/bash
# Aegis四足机器人 - 一键运行脚本
# Usage: ./run.sh [command]

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

echo "=========================================="
echo "  Aegis Quadruped Robot - Control Suite"
echo "=========================================="

# 检查Python
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}Error: python3 not found${NC}"
    exit 1
fi

# 检查依赖
python3 -c "import mujoco" 2>/dev/null || {
    echo -e "${YELLOW}Installing dependencies...${NC}"
    pip install -r requirements.txt
}

# 运行指定任务或全部任务
COMMAND=${1:-"help"}

case "$COMMAND" in
    "run")
        echo -e "${GREEN}Running all 10 tasks...${NC}"
        python3 aegis_zmp.py
        ;;
    "bench"|"benchmark")
        echo -e "${GREEN}Running performance benchmark...${NC}"
        python3 performance_benchmark.py
        ;;
    "algo"|"algorithms")
        echo -e "${GREEN}Testing advanced algorithms...${NC}"
        python3 advanced_algorithms.py
        ;;
    "all")
        echo -e "${CYAN}Running complete test suite...${NC}"
        echo ""
        echo -e "${GREEN}[1/3] Running main tasks...${NC}"
        python3 aegis_zmp.py
        echo ""
        echo -e "${GREEN}[2/3] Testing algorithms...${NC}"
        python3 advanced_algorithms.py
        echo ""
        echo -e "${GREEN}[3/3] Running benchmark...${NC}"
        python3 performance_benchmark.py
        echo ""
        echo -e "${CYAN}All tests complete!${NC}"
        ;;
    "help"|*)
        echo ""
        echo "Usage: ./run.sh [command]"
        echo ""
        echo "Commands:"
        echo "  run        - Run all 10 locomotion tasks"
        echo "  bench      - Run performance benchmark suite"
        echo "  algo       - Test advanced control algorithms"
        echo "  all        - Run complete test suite"
        echo "  help       - Show this help message"
        echo ""
        echo "Examples:"
        echo "  ./run.sh run      # Run main tasks"
        echo "  ./run.sh bench    # Run benchmark"
        echo "  ./run.sh all      # Run everything"
        echo ""
        ;;
esac

echo ""
echo -e "${GREEN}Done!${NC}"
