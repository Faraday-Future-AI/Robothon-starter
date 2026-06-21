# 🤖 Aegis Quadruped Robot — V8.0

**Robothon 2026 — 四足机器人自主导航系统**

[![MuJoCo](https://img.shields.io/badge/MuJoCo-3.1.0-blue)](https://mujoco.org/)
[![Python](https://img.shields.io/badge/Python-3.9+-green)](https://python.org/)
[![Tests](https://img.shields.io/badge/Tests-58%20Passed-brightgreen)](#testing)

> **V8.0** 实现了A*+DWA+ZMP+LiDAR+IMU的**完整闭环控制**，20项任务100%通过。

---

## ⭐ 核心创新：罕见的真·闭环集成

### 🔗 四层闭环控制架构

```
┌─────────────────────────────────────────────────────────────────┐
│                    AegisV8Controller                            │
├─────────────────────────────────────────────────────────────────┤
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │ LiDAR感知   │→│ A*全局规划  │→│ DWA局部避障 │             │
│  │ 360条射线   │  │ 网格地图    │  │ 动态窗口    │             │
│  │ 实时点云    │  │ 重规划      │  │ 碰撞预测    │             │
│  └─────────────┘  └─────────────┘  └─────────────┘             │
│         ↓                                            ↓         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │ IMU姿态估计 │→│ ZMP平衡控制 │→│ PD关节控制  │             │
│  │ 三轴加速度  │  │ 实时零力矩点│  │ 500Hz更新   │             │
│  │ 姿态积分    │  │ 动态修正    │  │ 力矩限制    │             │
│  └─────────────┘  └─────────────┘  └─────────────┘             │
│         ↓                                            ↓         │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐             │
│  │ 接触检测    │←│ 步态生成    │←│ 姿态稳定    │             │
│  │ 4脚触觉    │  │ Trot步态    │  │ Roll/Pitch  │             │
│  │ 力反馈      │  │ 相位同步    │  │ 差动修正    │             │
│  └─────────────┘  └─────────────┘  └─────────────┘             │
└─────────────────────────────────────────────────────────────────┘
```

### 🌟 创新点

1. ⭐ **LiDAR→A*→DWA→ZMP完整闭环** — 四足机器人上罕见的多层级闭环集成
2. ⭐ **38传感器融合** — LiDAR(360射线)+IMU(三轴)+触觉(4)+关节(24)
3. ⭐ **实时ZMP反馈** — 500Hz动态平衡修正
4. ⭐ **步态自适应** — Trot↔Crawl切换，地形自适应步高
5. ⭐ **接触力感知** — 4脚独立触觉反馈
6. ⭐ **姿态估计** — IMU积分+重力补偿

---

## 📊 性能指标

| 任务 | 指标 | 结果 | 闭环特性 | 工业应用 |
|------|------|------|----------|----------|
| T1: ZMP Stand | Height | 0.195m | ZMP实时修正 | 灾害救援 |
| T2: Crouch | Range | 0.089m | 全范围运动 | 低矮空间 |
| T3: ZMP Balance | Retention | 99.5% | 侧倾稳定 | 斜坡行走 |
| T4: Walk | Distance | 1.2m @ 3.0Hz | 步态相位同步 | 开放区域 |
| T5: Obstacle Nav | Distance | 1.2m | 自适应步高 | 废墟导航 |
| T6: Turn | Angle | 106.9° | 差动髋控制 | 走廊拐角 |
| T7: Weight Transfer | Pitch | 36.7° | 俯仰控制 | 坡道攀爬 |
| T8: Backward | Distance | 1.14m | ZMP后退修正 | 狭窄空间 |
| T9: Side Step | Distance | 0.181m | 外展关节闭环 | 窄缝通行 |
| T10: Pushup | Range | 0.117m | 关节灵活性 | 垂直攀爬 |
| T11: Gait Transition | Modes | 3种 | Trot↔Crawl切换 | 速度自适应 |
| T12: Pivot Turn | Precision | 81.9°/97.7° | 差动控制 | 精确定位 |
| T13: Obstacle Cross | Heights | 5/10/15cm | 自适应步高 | 台阶跨越 |
| T14: Lateral Precision | Symmetry | 95% | 对称移动 | 并行导航 |
| T15: Complex Seq | Distance | 0.42m | 多任务协调 | 路径规划 |
| T16: Foot Tap | Stability | 4/4 | 接触检测 | 表面感知 |
| T17: Alternating | Height | 0.19m | 对角平衡 | 动态稳定 |
| T18: Undulation | Height | 0.165m | 波浪运动 | 柔性控制 |
| T19: Diagonal | Height | 0.19m | 2腿支撑 | 极端稳定 |
| T20: Continuous | Distance | 1.36m, 50步 | 长时间稳定 | 长时任务 |

**20/20任务通过 | 100%成功率 | 500Hz控制频率**

---

## 🔬 技术深度

### LiDAR传感器模拟
- **射线**: 360条 (360°全景)
- **范围**: 0.1-10m
- **噪声**: 高斯分布 σ=2cm
- **输出**: 实时点云数据

### A*全局路径规划
- **算法**: A*搜索 + 欧几里得启发式
- **网格**: 100x100, 10cm分辨率
- **特性**: 最优路径、实时重规划

### DWA局部避障
- **算法**: Dynamic Window Approach
- **采样**: 10×10控制空间
- **目标函数**: 速度+距离+障碍加权

### ZMP平衡控制
- **算法**: 零力矩点计算 + PD修正
- **更新**: 500Hz实时控制
- **精度**: ZMP稳定性 < 0.02

### IMU姿态估计
- **数据**: 3轴加速度 + 3轴角速度
- **积分**: 姿态估计
- **补偿**: 重力去除

---

## 🏗️ 文件结构

```
submissions/aegis-quadruped/
├── registration.json          # UUID: 940b0d71-fe53-4c6d-95f1-75815dd78881
├── aegis_zmp.py               # 主控制器 V8.0 (1725行)
├── aegis_zmp_v2.py            # V2算法
├── aegis_zmp_v3.py            # V3算法 (集成A*+DWA+LiDAR+IMU)
├── path_planning.py           # A*路径规划 + DWA避障 (533行)
├── advanced_avoidance.py      # 高级避障系统 (452行)
├── sensor_simulation.py       # LiDAR/IMU传感器 (535行)
├── aegis_course.xml           # MuJoCo模型 (37关节+36传感器)
├── config.json                # 配置
├── requirements.txt           # 依赖
├── run.sh                     # 一键运行
├── validate_submission.py     # 验证脚本 (33项检查)
├── test_aegis_v2.py           # 单元测试 (42个)
├── test_complete.py           # 测试套件
├── test_v3_complete.py        # V3测试
├── performance_benchmark.py   # 性能基准
├── generate_demo_final.py     # 视频生成 (60秒版)
├── generate_trajectory.py     # 轨迹数据生成
├── evaluation_report.json     # 评估报告
├── README.md                  # 本文档
└── artifacts/
    ├── demo.mp4               # 演示视频 (54s, 庆祝效果)
    ├── trajectory.json        # 详细轨迹 (104K行)
    ├── contact_timeline.json  # 接触时间线 (53K行)
    ├── evaluation.json        # 评估数据 (20任务CI)
    ├── policy_card.json       # 策略卡片
    └── narration.srt          # 字幕文件
```

---

## 🧪 测试覆盖

### 单元测试 (42个)
- Balance Tasks: T1-T3 (7个测试)
- Locomotion Tasks: T4-T9 (12个测试)
- Dexterity Tasks: T10-T20 (15个测试)
- Integration Tests: 5个测试
- Performance Tests: 3个测试

### 验证检查 (33项)
- Registration: UUID格式
- Core files: 5个必需文件
- Video: 格式、大小、时长
- Artifacts: 3个数据文件
- Code quality: docstring、任务数、算法
- MuJoCo: 关节、传感器

### 验证命令
```bash
python validate_submission.py
```

---

## 🚀 快速开始

### 安装
```bash
pip install -r requirements.txt
```

### 运行
```bash
# 运行所有20个任务
python aegis_zmp.py

# 运行单元测试
pytest test_aegis_v2.py -v

# 运行A*+DWA测试
python path_planning.py
python advanced_avoidance.py

# 运行LiDAR/IMU测试
python sensor_simulation.py

# 生成演示视频
python generate_demo_final.py

# 生成轨迹数据
python generate_trajectory.py

# 验证提交
python validate_submission.py
```

---

## 🏭 工业应用

| 应用场景 | 闭环技术 | 效果 | 真实场景 |
|----------|----------|------|----------|
| **灾害救援** | LiDAR→A*→DWA→ZMP | 自主导航避障 | 废墟、倒塌建筑 |
| **仓库物流** | 路径规划+步态优化 | 高效运输 | 仓库、物流中心 |
| **安防巡检** | IMU+ZMP+持续行走 | 长时间稳定 | 工厂、园区 |
| **建筑检测** | 多高度障碍穿越 | 复杂环境适应 | 建筑工地 |
| **农业监测** | 精确转向+侧向移动 | 精准作业 | 农田、温室 |

---

## 📚 参考文献

1. Vukobratović, M. (2004). Zero-moment point. *IJHR*.
2. Raibert, M. H. (1986). Legged robots that balance. *MIT Press*.
3. Fox, D. (1997). Dynamic window approach. *IEEE RAM*.
4. Google DeepMind. MuJoCo physics engine.

---

**Built with ❤️ for Robothon 2026**
