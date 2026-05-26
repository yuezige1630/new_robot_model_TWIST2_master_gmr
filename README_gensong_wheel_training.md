# gensong_wheel RL Training Commands

Run from the training script directory:

```bash
cd /home/robot-zhao/gensong_gmr/TWIST2-master/legged_gym/legged_gym/scripts
```

## Debug Smoke Test

Use this first to verify Isaac Gym can load `gensong_wheel_rl.urdf`.

```bash
python train.py \
  --task gensong_wheel_priv_mimic \
  --proj_name gensong_wheel_priv_mimic \
  --exptid debug_gensong \
  --num_envs 4 \
  --debug \
  --no_wandb
```

## Teacher Policy

```bash
python train.py \
  --task gensong_wheel_priv_mimic \
  --proj_name gensong_wheel_priv_mimic \
  --exptid gensong_wheel_priv_mimic_001 \
  --rl_device cuda:0 \
  --sim_device cuda:0 \
  --no_wandb
```

## Student Mimic Policy

```bash
python train.py \
  --task gensong_wheel_stu_mimic \
  --proj_name gensong_wheel_stu_mimic \
  --exptid gensong_wheel_stu_mimic_001 \
  --teacher_exptid gensong_wheel_priv_mimic_001 \
  --teacher_checkpoint -1 \
  --rl_device cuda:0 \
  --sim_device cuda:0 \
  --no_wandb
```

## Student RL Fine-Tuning

```bash
python train.py \
  --task gensong_wheel_stu_rl \
  --proj_name gensong_wheel_stu_rl \
  --exptid gensong_wheel_stu_rl_001 \
  --teacher_exptid gensong_wheel_priv_mimic_001 \
  --teacher_checkpoint -1 \
  --rl_device cuda:0 \
  --sim_device cuda:0 \
  --no_wandb
```

## 参数说明（每个参数的意义）

- `--task`
  - 指定训练任务名（决定使用哪套环境配置、奖励函数、策略结构）。
  - 示例：
    - `gensong_wheel_priv_mimic`：Teacher/Privileged mimic 训练。
    - `gensong_wheel_stu_mimic`：Student mimic 训练。
    - `gensong_wheel_stu_rl`：Student RL 微调训练。

- `--proj_name`
  - 实验项目名，用于日志分组与结果目录归类（通常也用于 WandB project 名称）。

- `--exptid`
  - 当前实验运行 ID（run 名）。建议每次训练用新 ID，便于区分不同实验。

- `--num_envs`
  - 并行仿真环境数量。数值越大吞吐越高，但显存/算力占用也越高。
  - Debug 时可用较小值（如 `4`）快速验证流程。

- `--debug`
  - 调试模式开关。开启后通常会使用更轻量配置，便于快速 smoke test 与报错定位。

- `--no_wandb`
  - 关闭 WandB 在线日志上传。适合离线调试或不需要云端记录时使用。

- `--rl_device`
  - 强化学习计算设备（策略前向、反向、优化器等），常见为 `cuda:0` 或 `cpu`。

- `--sim_device`
  - 物理仿真计算设备（Isaac Gym 模拟），常见为 `cuda:0` 或 `cpu`。

- `--teacher_exptid`
  - 指定教师策略实验 ID。Student mimic / Student RL 阶段会从该教师实验加载策略进行蒸馏或指导。

- `--teacher_checkpoint`
  - 指定教师策略的 checkpoint 编号。
  - `-1` 通常表示自动选择该实验下“最新” checkpoint。
