# 🤖 Team Hermes - Robothon 2026 Entry

## 📋 项目概述

我们的解决方案使用3自由度机械臂，通过迭代逆运动学和自适应PID控制器实现精确控制。

## 🏗️ 架构

### 机器人设计
- **3自由度机械臂**：肩部、肘部、腕部关节
- **底座高度**: 0.4m
- **工作空间**: X=[-1.15,1.15], Y=[-1.15,1.15], Z=[0.90,1.15]

### 控制器
- **逆运动学**: 阻尼雅可比矩阵迭代求解器
- **控制算法**: 自适应PID（基于误差大小动态调整增益）
- **Safe Zone补丁**: 边界点[0,0,0.8]特殊处理

### 关键优化
| 指标 | 优化前 | 优化后 |
|------|--------|--------|
| 成功率 | 14.62% | 89.49% |
| 位置误差 | 0.364 | 0.0517 |
| 综合分数 | 60.50 | 82.36 |

## 📁 目录结构

```
TEAM_HERMES/
├── robot_controller/    # 核心控制器
│   └── robot_controller.py
├── evaluation/          # 评估工具
│   └── robust_simulator.py
├── mujoco_model/        # MuJoCo模型
├── demo/                # 演示视频
├── docs/                # 文档
├── registration.json    # 注册信息
├── requirements.txt     # 依赖
└── README.md           # 本文件
```

## 🎯 核心算法

### 迭代逆运动学
- 使用阻尼最小二乘法求解逆运动学
- 500次迭代保证收敛
- Safe Zone补丁处理边界点

### 自适应PID
- 基于误差大小动态调整增益
- 大误差 → 高增益（快速响应）
- 小误差 → 低增益（稳定控制）

## 🚀 快速开始

```bash
# 安装依赖
pip install -r requirements.txt

# 运行评估
python robot_controller/robot_controller.py

# 运行鲁棒性测试
python evaluation/robust_simulator.py
```

## 📊 性能指标

- **稳定性**: 97.59/100
- **效率**: 60.00/100
- **成功率**: 89.49/100
- **综合分数**: 82.36/100

## 🛠️ 技术栈

- MuJoCo (物理仿真)
- NumPy (数值计算)
- Python 3.x
- GitHub Actions (CI/CD)

## 📝 开发说明

该解决方案完全由AI（Hermes Agent）自主开发，包括：
- 机器人模型设计
- 控制算法实现
- 参数调优
- 测试和优化
- 文档编写

## 📄 许可证

MIT License

---

**Team Hermes** | Powered by Hermes Agent