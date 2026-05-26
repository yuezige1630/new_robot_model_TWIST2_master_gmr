# TWIST2 数据流脚本说明（README 副本）

本文档专门解释这两个脚本在不同数据流下的用法：

- `run_sdk_gmr_redis_mujoco.sh`
- `run_redis_to_ros2_command.sh`

---

## 0) 环境准备（Conda）

代码环境建议 Ubuntu `20.04/22.04`，先创建 `gmr` conda 环境：

```bash
conda create -n gmr python=3.10 -y
conda activate gmr
```

在 `TWIST2-master` 根目录安装（开发模式）：

```bash
pip install -e .
```

---

## 1) `run_sdk_gmr_redis_mujoco.sh`

### 作用

把**输入流（SDK 或 CSV）**经过 GMR 重定向后写入 Redis，并启动 MuJoCo viewer 可视化。

数据流：

`SDK/CSV -> xrobot_to_gensong_stream -> Redis -> redis_gensong_mujoco_viewer`

### 支持的输入流

- `STREAM_SOURCE=sdk`：实时读取 DataRead SDK（默认）
- `STREAM_SOURCE=csv`：离线回放 CSV

### 常用环境变量

- `CONDA_ENV`：默认 `gmr`
- `REDIS_IP` / `REDIS_PORT` / `REDIS_DB`：默认 `localhost:6379/0`
- `ROBOT`：默认 `gensong_wheel`
- `TARGET_FPS`：写 Redis 频率（默认 `100`）
- `VIEWER_FPS`：MuJoCo viewer 频率（默认 `60`）
- `STALE_TIMEOUT`：丢帧容忍时间（默认 `0.2` 秒）
- `CSV_FILE`：指定单个 CSV
- `CSV_DIR`：不指定 `CSV_FILE` 时，从目录里选最新 `.csv`
- `CSV_LOOP`：`true/1/yes` 时循环回放

### 示例 A：实时 SDK（默认）

```bash
bash TWIST2-master/run_sdk_gmr_redis_mujoco.sh
```

### 示例 B：CSV 回放（单文件）

```bash
STREAM_SOURCE=csv \
CSV_FILE=/home/rootx/Work/GMR/TWIST2-master/dataset/sdk_csv/unreal_only_1.csv \
bash TWIST2-master/run_sdk_gmr_redis_mujoco.sh
```

### 示例 C：CSV 循环回放

```bash
STREAM_SOURCE=csv \
CSV_FILE=/home/rootx/Work/GMR/TWIST2-master/dataset/sdk_csv/unreal_only_1.csv \
CSV_LOOP=true \
bash TWIST2-master/run_sdk_gmr_redis_mujoco.sh
```

---

## 2) `run_redis_to_ros2_command.sh`

### 作用

把 Redis 里的 `traj_qpos_gensong_wheel` / `traj_qvel_gensong_wheel` 转成 ROS2 `Float64MultiArray` 命令流发布到话题。

数据流：

`Redis -> redis_gensong_to_ros2_command.py -> ROS2 /command (+ /command_description)`

### 前提

- 已安装 ROS2（默认 `humble`）
- 能 `source` 到 ROS2 setup
- Redis 中已有轨迹键（可由上一个脚本产生）

### 常用环境变量

- `ROS_DISTRO`：默认 `humble`
- `ROS_SETUP`：默认 `/opt/ros/${ROS_DISTRO}/setup.bash`
- `ROS_WS_SETUP`：可选，你自己的工作空间 setup
- `REDIS_IP` / `REDIS_PORT` / `REDIS_DB`
- `RATE`：发布频率（默认 `100`）
- `COMMAND_TOPIC`：默认 `/command`
- `DESCRIPTION_TOPIC`：默认 `/command_description`

### 示例 A：使用默认 ROS2 环境

```bash
bash TWIST2-master/run_redis_to_ros2_command.sh
```

### 示例 B：指定 ROS 工作空间 setup

```bash
ROS_WS_SETUP=/path/to/your_ws/install/setup.bash \
bash TWIST2-master/run_redis_to_ros2_command.sh
```

### 示例 C：改发布话题和频率

```bash
RATE=200 \
COMMAND_TOPIC=/my_robot/command \
DESCRIPTION_TOPIC=/my_robot/command_description \
bash TWIST2-master/run_redis_to_ros2_command.sh
```

---

## 3) 两脚本组合场景（推荐）

### 场景 1：CSV -> MuJoCo 可视化（不走 ROS2）

终端 1：

```bash
STREAM_SOURCE=csv \
CSV_FILE=/home/robot-zhao/gensong_gmr/TWIST2-master/dataset/sdk_csv/unreal_only_1.csv \
bash TWIST2-master/run_sdk_gmr_redis_mujoco.sh
```

### 场景 2：CSV/SDK -> Redis -> ROS2 控制

终端 1（生产 Redis 轨迹）：

```bash
STREAM_SOURCE=csv \
CSV_FILE=/home/robot-zhao/gensong_gmr/TWIST2-master/dataset/sdk_csv/unreal_only_1.csv \
bash TWIST2-master/run_sdk_gmr_redis_mujoco.sh
```

终端 2（桥接到 ROS2）：

```bash
bash TWIST2-master/run_redis_to_ros2_command.sh
```

---

## 4) `scripts/record_unreal_sdk_csv.py`（SDK 录制为 CSV）

### 作用

从 `unrealRobotStreamer` 读取实时 SDK 数据并落盘为 CSV，供后续 `STREAM_SOURCE=csv` 回放使用。

数据流：

`SDK -> record_unreal_sdk_csv.py -> logs/sdk_csv/*.csv -> run_sdk_gmr_redis_mujoco.sh`

### 常用参数

- `--output`：输出 CSV 路径；不填则自动写到 `logs/sdk_csv/unreal_sdk_时间戳.csv`
- `--duration`：录制秒数，`0` 表示直到 `Ctrl-C`
- `--fps`：采样频率，默认 `100`
- `--max_frames`：最多写入多少行，`0` 表示不限制
- `--body_names`：`xrobot` / `unreal` / `both`（默认 `both`）
- `--include_invalid`：即使当前帧 body 无效也写入（默认跳过无效 body）
- `--flush_every`：每 N 行 flush 一次（默认 `50`）
- `--print_every`：每 N 行打印一次进度（默认 `100`）

### 示例 A：录制 30 秒（默认参数）

```bash
python3 TWIST2-master/scripts/record_unreal_sdk_csv.py --duration 30
```

### 示例 B：指定输出文件 + 100Hz

```bash
python3 TWIST2-master/scripts/record_unreal_sdk_csv.py \
  --output TWIST2-master/dataset/sdk_csv/my_session.csv \
  --duration 60 \
  --fps 100
```

### 示例 C：只记录 xrobot 命名 + 限制 5000 帧

```bash
python3 TWIST2-master/scripts/record_unreal_sdk_csv.py \
  --body_names xrobot \
  --max_frames 5000
```

### 录制后直接回放

```bash
STREAM_SOURCE=csv \
CSV_FILE=/home/robot-zhao/gensong_gmr/TWIST2-master/dataset/sdk_csv/my_session.csv \
bash TWIST2-master/run_sdk_gmr_redis_mujoco.sh
```

---

## 5) 故障排查

- 报 `Redis ... not reachable`：检查 `REDIS_IP/PORT/DB`，或先启动本地 `redis-server`。
- `run_sdk_gmr_redis_mujoco.sh` 启动后无动作：确认 `STREAM_SOURCE` 与 `CSV_FILE/CSV_DIR` 正确。
- `record_unreal_sdk_csv.py` 无法启动：检查 DataRead SDK 与 `deploy_gensong/io/unreal_streamer.py` 依赖是否可加载。
- ROS2 脚本提示找不到 setup：设置 `ROS_SETUP` 或 `ROS_WS_SETUP` 到真实路径。
- ROS2 有话题但控制不动：确认下游订阅的是 `COMMAND_TOPIC` 指定的话题名，且消息类型为 `Float64MultiArray`。
