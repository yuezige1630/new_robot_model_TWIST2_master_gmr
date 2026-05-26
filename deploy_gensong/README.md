# deploy_gensong

Standalone real-time pipeline for `gensong_wheel` (does not modify `deploy_real/`).

## What it does

- Reads live motion from `unrealRobotStreamer`
- Converts body data to Unreal/BVH-style `human_frame`
- Runs GMR retargeting: `src_human="real" -> tgt_robot="gensong_wheel"` by default
- Maps dexterous hand tracking to 11-DoF hand references per side
- Applies EMA smoothing + joint speed limit + stale protection
- Publishes trajectory references to Redis (`traj_*_gensong_wheel`)
- Optionally records sessions and exports a motion `.pkl`

## Redis keys

- `traj_qpos_gensong_wheel`: full qpos reference (`float[]`)
- `traj_qvel_gensong_wheel`: qvel reference (`float[]`)
- `traj_hand_left_gensong_wheel`: left hand 11-DoF (`float[11]`)
- `traj_hand_right_gensong_wheel`: right hand 11-DoF (`float[11]`)
- `traj_meta_gensong_wheel`: metadata JSON

## Run

```bash
python3 deploy_gensong/xrobot_to_gensong_stream.py \
  --redis_ip localhost \
  --target_fps 100 \
  --stale_timeout 0.2 \
  --src_human real
```

## Run without DataRead SDK (fake stream)

```bash
python3 deploy_gensong/xrobot_to_gensong_stream.py \
  --fake_stream \
  --fake_retarget \
  --no_redis \
  --redis_ip localhost \
  --target_fps 100 \
  --max_steps 500
```

Useful fake-stream options:

- `--fake_source_fps`: source FPS of synthetic motion (default `60`)
- `--fake_motion_scale`: motion amplitude scale (default `1.0`)
- `--fake_drop_body_every`: periodically drop body frames to test stale protection
- `--fake_retarget`: bypass GMR (for environments without `mink`/GMR deps)
- `--fake_nq`: qpos dimension used by fake retarget (default `64`)
- `--max_steps`: auto-stop after N published packets (good for quick smoke tests)
- `--no_redis`: dry-run mode (no Redis dependency, no output keys)

## Notes

- This path is independent from `deploy_real/`.
- It intentionally does **not** publish `actuator_pos`; WBC is expected to consume trajectory references and enforce constraints.
