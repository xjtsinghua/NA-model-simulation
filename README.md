# 并行仿真代码部署说明

## 文件夹内容

```
simulation_deploy/
├── simulation_main.py    # 主程序入口
├── newV2.py              # 控制算法（Surr类）
├── api_tools.py          # API工具函数
├── config_manager.py     # 配置管理
├── lasvsim_sdk.py       # 仿真SDK封装
├── simulation_config.json # 仿真配置
├── requirements.txt      # Python依赖
├── run_simulation.sh     # Linux运行脚本
└── README.md            # 本文件
```

---

## 文件说明

### 核心文件

| 文件 | 用途 |
|------|------|
| **simulation_main.py** | 主入口文件，包含并行仿真逻辑、TaskLogger、配置加载 |
| **newV2.py** | Surr类控制算法实现，包含update、find_vehs、get_track_info等核心方法 |
| **api_tools.py** | API工具函数封装，get_veh_info、get_ref_paths、get_ctrl_vehs等 |
| **config_manager.py** | 配置管理模块，加载/保存仿真配置 |
| **lasvsim_sdk.py** | 仿真SDK封装类CoSimAPI |
| **simulation_config.json** | 仿真配置文件，包含num_tasks、max_workers、scenario等 |
| **requirements.txt** | Python依赖列表 |

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 修改配置

编辑 `simulation_config.json`：

```json
{
    "num_tasks": 4,
    "max_workers": 4,
    "max_steps": 1600,
    "scenario": ["yizhuang_A"],
    "seed": 42,
    "retries": 3,
    "delay": 5,
    "num_ctrl_vehicles": 10,
    "control_test_vehicle": false,
    "use_thread_pool": true
}
```

### 3. 运行仿真

```bash
python simulation_main.py
```

或设置向导模式：

```bash
python simulation_main.py -s
```

---

## 配置参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| num_tasks | 并行任务数 | 4 |
| max_workers | 最大并行worker数 | 4 |
| max_steps | 每任务仿真步数 | 1600 |
| scenario | 仿真场景列表 | ["yizhuang_A"] |
| num_ctrl_vehicles | 控制车辆数量 | 10 |
| use_thread_pool | 使用线程池(true)或进程池(false) | true |

---

## 目录结构

仿真数据保存到 `phd_data/` 目录：

```
phd_data/
├── yizhuang_A/
│   ├── 20260529_123523/
│   │   ├── task_0/
│   │   │   ├── task_0.log
│   │   │   └── trajectory_0.csv
│   │   └── task_1/
│   └── ...
└── statistics/
```

---

## 注意事项

1. 确保仿真服务器API可访问
2. 多车辆控制时num_ctrl_vehicles不要超过场景中NPC车辆数量
3. 使用use_thread_pool=true适合IO密集型任务