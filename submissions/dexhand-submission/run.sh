#!/bin/bash
# DexHand Data Collector - Run Script

set -e

echo "========================================"
echo "  DexHand Data Collector"
echo "========================================"

# Check Python
if ! command -v python3 &> /dev/null; then
    echo "Error: python3 not found"
    exit 1
fi

# Install dependencies if needed
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate

echo "Installing dependencies..."
pip install -q -r requirements.txt

# Run mode selection
case "${1:-demo}" in
    demo)
        echo "Running demo mode..."
        python3 main.py --mode demo --scene assets/scenes/demo_arena.xml
        ;;
    teleop)
        echo "Running teleoperation mode..."
        python3 teleop_keyboard.py --scene assets/scenes/demo_arena.xml
        ;;
    validate)
        echo "Running hardware validation..."
        python3 main.py --mode validate --scene assets/scenes/demo_arena.xml
        ;;
    train)
        echo "Running training mode..."
        python3 main.py --mode train --neural_epochs 10 --rl_iterations 5
        ;;
    video)
        echo "Generating demo video..."
        python3 record_video.py --output demo.mp4 --duration 90
        ;;
    *)
        echo "Usage: ./run.sh [demo|teleop|validate|train|video]"
        exit 1
        ;;
esac

echo "Done!"
