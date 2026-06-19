#!/usr/bin/env python
"""
双机器人协同搬运 - 快速启动脚本
"""

import sys

def main():
    print("="*60)
    print("双机器人协同搬运重载物体 - MuJoCo 仿真")
    print("="*60)
    print()
    
    try:
        import complete_demo
        sys.exit(complete_demo.main())
    except KeyboardInterrupt:
        print("\n用户中断")
        return 130
    except Exception as e:
        print(f"运行错误: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == '__main__':
    sys.exit(main())
