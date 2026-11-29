# TM7S OpenPI project context

This repository contains a custom pi0.5 policy for a Techman TM7S robot. These
instructions apply to the entire repository and are intended to let a new agent
continue the work without reconstructing the training history.

## Safety and authorization

- Never start or resume a training process unless the user explicitly asks for
  that specific run. In particular, do not invoke `scripts/train.py` on your own.
- Never send commands to the physical robot without explicit user approval.
- Develop and validate real-robot integration in prediction-only/dry-run mode
  first. Before actuation, require joint position/velocity/acceleration limits,
  a TCP workspace check, gripper limits, stale-observation handling,
  communication timeouts, and an independently accessible emergency stop.
- Treat empirical training-data ranges as diagnostics, not certified robot
  safety limits.
- Do not commit datasets, checkpoints, W&B files, or evaluation outputs. They
  are excluded by `.gitignore`.

## Current setup: joint space, step-wise delta actions

The project moved from Cartesian TCP actions to joint space on 2026-11-20. The
older TCP-space datasets, checkpoints, and norm stats were deleted from this
server. Do not mix TCP-space and joint-space artifacts, resume from one into the
other, or compare their losses.

There are four joint-space configs in `src/openpi/training/config.py`. They
share the model and action convention but use different datasets (see
"Dataset"). Only the 1128 dataset is on this server now; the older configs stay
because serving their checkpoints needs the config by name.

- `pi05_tm7s_joint_delta_lora`: 54-episode, 4-task 1119 dataset.
  - Experiment `tm7s_joint_delta_54ep`, trained to step 9999 on 2026-11-20:
    `checkpoints/pi05_tm7s_joint_delta_lora/tm7s_joint_delta_54ep/9999`. Not yet
    evaluated or selected.
  - Norm stats: `assets/pi05_tm7s_joint_delta_lora/local/tm7s_joint_delta_1119/norm_stats.json`.
- `pi05_tm7s_joint_delta_1125_lora`: 50-episode, single-task 1125 dataset.
  - Experiment `tm7s_joint_delta_1125_50ep`, trained to step 9999 on
    2026-11-25 on one GPU (about 79 minutes, final loss about 0.017):
    `checkpoints/pi05_tm7s_joint_delta_1125_lora/tm7s_joint_delta_1125_50ep/{5000,9999}`.
  - Step 9999 (without `train_state/`) is in the private Hugging Face repo
    `reinaldoyang5/pi05-tm7s-joint-delta-1125-50ep`.
  - Norm stats: `assets/pi05_tm7s_joint_delta_1125_lora/local/tm7s_joint_delta_1125/norm_stats.json`.
- `pi05_tm7s_joint_delta_1127_lora`: 205-episode, 8-task 1127 dataset. It
  replaced the lab PC's `pi05_tm7s_joint_delta_205ep_lora` (same dataset,
  batch 3 for 10k steps), which the user dropped on 2026-11-29.
  - Recipe (confirmed by the user 2026-11-28): global batch 30 (10 per GPU on
    3 GPUs), 15,000 steps (about 6.5 passes over 68,688 frames), cosine
    schedule with warmup 1,000, peak 2.5e-5, decay ending at step 15,000.
    Steps 5000, 10000 and 14999 are kept for rollout comparison. The user
    weighed 10k steps (about 4.4 passes) and the openpi/LeRobot LIBERO recipes
    (about 28 and 7 passes) and chose 15k.
  - Batch 30 runs on all 3 GPUs (`CUDA_VISIBLE_DEVICES=0,1,2`), only when all
    3 are idle. No separate timed test: watch the first minutes of the run for
    out-of-memory errors and speed. If 10 per GPU does not fit, fall back to
    batch 24 with about 19,000 steps (same number of passes).
  - Norm stats: `assets/pi05_tm7s_joint_delta_1127_lora/local/tm7s_joint_delta_1127/norm_stats.json`.
  - Experiment `tm7s_joint_delta_1127_205ep`, trained to step 14999 on
    2026-11-28 on 3 GPUs (about 7.5 hours, about 44 GB per GPU, no
    out-of-memory errors): `checkpoints/pi05_tm7s_joint_delta_1127_lora/tm7s_joint_delta_1127_205ep/{10000,14999}`
    (step 5000 was deleted on 2026-11-28 at the user's request).
    Training loss about 0.016 at step 5000, 0.011 at 10000 and 0.0095 at
    14999, still falling slowly. There is no held-out loss, so choose the
    checkpoint by rollout, not by training loss. Not yet evaluated.
  - Steps 10000 and 14999 (without `train_state/`) are in the private Hugging
    Face repo `reinaldoyang5/pi05-tm7s-joint-delta-1127-205ep`, in folders
    `10000/` and `14999/`.
- `pi05_tm7s_joint_delta_1128_lora`: 239-episode, 8-task 1128 dataset. This is
  the current config.
  - Recipe (user, 2026-11-29): the 1127 recipe at the same number of passes.
    Global batch 30 on 3 GPUs, 18,000 steps (about 6.5 passes over 82,961
    frames), cosine schedule with warmup 1,200, peak 2.5e-5, decay ending at
    step 18,000. If fewer GPUs are free, keep 10 per GPU and scale the steps
    to the same number of passes.
  - Norm stats: `assets/pi05_tm7s_joint_delta_1128_lora/local/tm7s_joint_delta_1128/norm_stats.json`.
  - Seed 43 (set in the config). With the default seed 42, the loss turns NaN
    at step 3 every time (reproduced in a 150-step check on 2026-11-29). The
    first full run trained 18k steps on NaN and was deleted. The data, norm
    stats and code were checked and are not the cause; seed 43 trains
    normally. Always launch with `PYTHONUNBUFFERED=1` so loss lines reach the
    log, and stop a run on the first `loss=nan`.
  - Experiment `tm7s_joint_delta_1128_239ep` (seed 43) started 2026-11-29 at
    10:46 on 3 GPUs (about 44 GB per GPU, about 1.5-1.7 s per step, about
    8 hours):
    `checkpoints/pi05_tm7s_joint_delta_1128_lora/tm7s_joint_delta_1128_239ep/`.
- Compute norm stats with
  `uv run scripts/compute_norm_stats.py --config-name <config>` (it runs fine on
  CPU with `JAX_PLATFORMS=cpu`). Recompute them whenever the dataset or
  `exclude_episodes` changes; never reuse stats from another config.
- Training command (only when the user asks for the run; see the next section
  for choosing `<free_gpu>`):

  ```bash
  OPENPI_DATA_HOME=/data/reinaldoyang/openpi_cache \
  HF_DATASETS_CACHE=/data/reinaldoyang/hf_cache/datasets \
  CUDA_VISIBLE_DEVICES=<free_gpu> XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 \
    uv run scripts/train.py <config> --exp-name=<exp>
  ```

## Training server environment

The training server is shared with other users. Check these before every
training, norm-stats, or serving run on it:

- **Disk.**
  - Keep every large file on `/data` (7 TB). `/` and `/home` are a separate,
    shared 879 GB root disk that is nearly full.
  - openpi's download cache defaults to `~/.cache/openpi` on the root disk.
    Always set `OPENPI_DATA_HOME=/data/reinaldoyang/openpi_cache`. It holds the
    12 GB `pi05_base` weights and the PaliGemma tokenizer.
  - On 2026-11-20 a run without this setting filled `/` to 0 bytes free. The
    run left a truncated `pi05_base` download, which then failed with an Orbax
    `OUT_OF_RANGE ... byte range` error. Orbax still wrote
    `commit_success.txt`, so openpi will not re-download a truncated copy by
    itself; delete it first.
  - LeRobot writes a parquet cache through Hugging Face `datasets`, which
    defaults to `~/.cache/huggingface/datasets` on the root disk. Set
    `HF_DATASETS_CACHE=/data/reinaldoyang/hf_cache/datasets` for norm-stats,
    training, and dataset-loading commands.
  - Run `df -h / /data` before downloading anything large.
- **GPU.**
  - The server has three RTX 6000 Ada GPUs (48 GB each), and other users run
    jobs on them.
  - Run `nvidia-smi` first, pick idle GPUs, and always set
    `CUDA_VISIBLE_DEVICES` explicitly. Without it, JAX preallocates
    `XLA_PYTHON_CLIENT_MEM_FRACTION` of memory on every visible GPU and can
    crash other users' jobs.
  - The batch-3 configs (1119, 1125) use one GPU. The 1127 and 1128 configs
    (batch 30) use all three, data parallel (`fsdp_devices=1`); the global batch must be
    divisible by the number of visible GPUs.
  - With batch size 3, 10,000 steps took 79-91 minutes on 1, 2, or 3 GPUs
    alike (W&B runs 2026-10-26 to 2026-11-25). Extra GPUs only help with a
    larger global batch, which changes the recipe.
- **Launch.**
  - Start long runs detached
    (`nohup setsid ... > train_<exp>.log 2>&1 < /dev/null &`) so they survive
    the agent session. `*.log` is git-ignored.
  - If a run fails at startup, remove the stub
    `checkpoints/<config>/<exp>/` directory (or pass `--overwrite`) before
    relaunching.
  - W&B credentials are in `~/.netrc`.

- An inference installation needs the complete `params/` tree,
  `_CHECKPOINT_METADATA`, and the checkpoint's
  `assets/local/<repo_id name>/norm_stats.json` (`tm7s_joint_delta_1119`,
  `tm7s_joint_delta_1125`, `tm7s_joint_delta_1127` or
  `tm7s_joint_delta_1128`). `train_state/` is not
  required. Checkpoints use JAX/Orbax; preserve every file under `params/`,
  because individual OCDBT files are not independently usable.

## Model configuration

- pi0.5 with a 16-action horizon, a 32-dimensional internal action space, and
  `max_token_len=80`. The longest training prompt (the 1127 multi-object task,
  with a worst-case 7-dim state) was measured at 64 tokens.
- Both the Gemma 2B branch and 300M action expert use LoRA (`gemma_2b_lora`,
  `gemma_300m_lora`), initialized from `pi05_base`. Their original weights are
  frozen, but this is not strictly adapter-only: the full SigLIP vision encoder
  and the small action/time projections are trainable (about 467M of 3.40B
  parameters in the same recipe on the earlier TCP config).
- `ema_decay=None`, `fsdp_devices=1`, W&B logging. The 1119 and 1125 configs
  use 10,000 steps at global batch 3 with openpi's default schedule (its
  30,000-step decay never finishes in 10,000 steps); the 1127 and 1128 configs
  use the recipes listed under "Current setup".
- `LeRobotTM7SDataConfig` flags for this config, which must stay as set:
  - `use_delta_pose_actions=False`: the dataset already stores deltas, so no
    `DeltaActions`/`AbsoluteActions` transform is applied.
  - `wrap_rx=False`: `WrapAngles` maps dim 3 into `[0, 2*pi)`, which was meant
    for TCP `rx`. In joint space dim 3 is joint 4 (about -22.9 to 49.7 deg in
    the 1128 data), so
    wrapping would corrupt it. The data input transforms must be only
    `LiberoInputs`.

## State and action convention

Both are 7 values: six joints in radians, then gripper.

- `observation.state`: measured `joint_1..joint_6` (rad) plus the measured
  gripper as a continuous value `(85 - width_mm) / 85`
  (`0.0 = open = 85 mm`, `1.0 = closed`).
- `action`: `commanded_joints_t - measured_joints_t` (rad) for joints 1-6, plus
  a binary absolute gripper command (0 = open, 1 = closed).
  - The delta is step-wise: each step is relative to the measured joints at the
    same step, not to the state at the start of the chunk.
  - Recorded deltas are at most about 0.053 rad (3.05 deg) per step in the
    1128 data (0.04 rad, 2.3 deg, in the older 1119 data).
- Because no output delta transform is applied, the policy returns a `(16, 7)`
  chunk of joint deltas plus gripper, not absolute joint targets. To execute
  step `k`, command `measured_joints_now + actions[k, :6]`, reading the
  measured joints fresh at that step. TMRTC joint mode uses degrees.
- The gripper output is continuous near 0 or 1. The controller must clamp and
  discretize it, preferably with hysteresis (for example close at `>= 0.7`,
  open at `<= 0.3`, otherwise keep the current state).
- The live state, units, joint ordering, camera orientation/cropping, and
  gripper semantics must exactly match training.

## Camera and observation pipeline

The dataset contains two independent 640x480 camera streams, not stitched into
one image.

- `observation.images.table` becomes `observation/image`, then model input
  `base_0_rgb`.
- `observation.images.wrist` becomes `observation/wrist_image`, then model input
  `left_wrist_0_rgb`.
- A black `right_wrist_0_rgb` image is created and masked out.
- Each real image is independently converted to HWC `uint8`, resized/padded to
  224x224, and encoded by the shared SigLIP vision encoder.

Runtime observation schema:

```python
observation = {
    "observation/state": joints_rad_and_gripper,  # float, shape (7,)
    "observation/image": table_rgb,               # uint8 HWC
    "observation/wrist_image": wrist_rgb,         # uint8 HWC
    "prompt": task,                               # one of the task strings below
}
```

## Dataset

All joint-space datasets are LeRobot v3.0 at 15 Hz (the 16-step horizon covers
about 1.07 seconds). The newest one is the reference.

- 1128 (current): `data/tm7s_lerobot_joint_239ep_1128`, `repo_id`
  `local/tm7s_joint_delta_1128`. 239 episodes, 82,961 frames (157-951 per
  episode), 8 tasks, collected 2026-11-25 (50 episodes, 11,119 frames),
  2026-11-26 (76, 32,647), 2026-11-27 (79, 24,922) and 2026-11-28 (34,
  14,273: 20 "all the cups", 14 "paper cup"). The first three days are
  exactly the 1127 dataset.
  - Converted on this server on 2026-11-29 from `data/tm7s_raw` (1.7 GB raw,
    239 episodes in one folder per task) with `tm7s_teleop_rtrs` commit
    `bae2ce3`, cloned at `/data/reinaldoyang/tm7s_teleop_rtrs`, in openpi's
    environment (LeRobot 0.4.4, OpenCV). It took about 95 minutes:

    ```bash
    HF_DATASETS_CACHE=/data/reinaldoyang/hf_cache/datasets \
    HF_LEROBOT_HOME=/data/reinaldoyang/hf_cache/lerobot TMPDIR=/data/reinaldoyang/tmp \
    uv run python /data/reinaldoyang/tm7s_teleop_rtrs/teleoperation/convert_tm7s_to_lerobot.py \
      --raw-root data/tm7s_raw --output-root data/tm7s_lerobot_joint_239ep_1128 \
      --repo-id local/tm7s_joint_delta_1128 --action-space joint --expected-episodes 239
    ```

    The converter refuses to write over an existing output folder. Episodes
    are sorted by name (their timestamps), so `--max-episodes N` takes the
    oldest N.
  - Verified on all frames (2026-11-29): contiguous indices and 15 Hz
    timestamps, episode metadata consistent with the data, both videos have
    82,961 frames, no NaNs, state equals the auxiliary measured joints,
    gripper state `(85 - width_mm) / 85`, gripper commands only 0/85 mm.
  - Each episode ends with the recorded settle and automatic return-home
    motion, so the policy also learns to drive home after the task. The
    camera perspective changed after the 1119 data, so never merge these
    episodes with the 1119 dataset.
  - Idle frames (zero joint delta) occur only in runs under 1 second, at
    episode start/end and around gripper actions. Cup tasks sometimes close
    the jaws to under 3 mm.
- Older datasets, no longer on this server; their norm stats and checkpoints
  remain:
  - 1127: `data/tm7s_lerobot_joint_205ep_1127`, `local/tm7s_joint_delta_1127`.
    The first 205 episodes (68,688 frames) of the 1128 dataset; rebuild it with
    `--max-episodes 205`.
  - 1125: `data/tm7s_lerobot_joint_50ep_1125`, `local/tm7s_joint_delta_1125`.
    50 episodes, 11,119 frames, single bowl task. A first copy was taken
    mid-conversion (truncated parquet files); if a dataset will not open,
    check that conversion finished.
  - 1119: `data/tm7s_lerobot_joint_54ep_1119`, `local/tm7s_joint_delta_1119`.
    54 episodes, 32,994 frames, 4 tasks. Converted with `tm7s_teleop_rtrs`
    (commit `bae2ce3`), 17 deg/s collection speed limit.
- Both cameras use AV1 video, decoded with the PyAV backend.
- `auxiliary.*` columns (raw joints, gripper widths in mm) are not model inputs.
- The prompt is the per-episode `task`. Use these exact strings at inference
  (1128 counts; 1127 had 10 "all the cups" and 11 "paper cup" episodes):
  - 60 episodes: `Pick up the bowl and place it in the green basket`
  - 50 episodes: `Pick up the orange cup and place it in the red basket`
  - 26 episodes: `Pick up all the bowls and place it in the green basket and Pick up all the cups and place it in the red basket`
  - 4 episodes: the same task with lowercase `and pick up all the cups`. The
    user decided (2026-11-27) to leave the dataset as-is; use the 26-episode
    capitalized spelling at inference.
  - 24 episodes: `Pick up all the bowls and place it in the green basket`
  - 20 episodes: `Pick up the white cup and place it in the red basket`
  - 30 episodes: `Pick up all the cups and place it in the red basket`
  - 25 episodes: `Pick up the paper cup and place it in the red basket`
- The 1119 checkpoint was trained on different strings, including
  `Pick up all the bowl and place it in the green basket` and the lowercase
  multi-object task. Use the 1119 strings with that checkpoint.
- Dependency compatibility requires the repository's `pyarrow<26` override;
  use the committed `uv.lock`.

## Tools that still assume TCP space

These were written for the earlier Cartesian models and are not compatible with
the joint-delta policy as they stand:

- `examples/tm7s/evaluate_offline.py` reports TCP position error in metres from
  action dims 0-2. Joint-space evaluation needs per-joint error in radians
  (optionally TCP error through forward kinematics). It must never be
  repurposed to send robot commands.
- `examples/tm7s/rollout.py` streams Cartesian TCP targets. See the next
  section for what must change.

Build or adapt either only when the user asks. A rollout client must start in
prediction-only mode and follow the safety rules above. Ask the user for the
confirmed safety limits before implementing command execution.

## Adapting `examples/tm7s/rollout.py` to joint space

Ask the user whether to add a joint mode to `rollout.py` or write a separate
script. Keep the TCP path working, because the archived TCP checkpoint still
depends on it.

### Hardware dependencies

`rollout.py` imports its hardware primitives from the `tm7s_keyboard_teleop`
repository (`--teleop-root`, default `/home/reinaldoyang/tm7s_keyboard_teleop`).
The modules are `teleoperation.tmrtc_cartesian_xyz_teleop`,
`teleoperation.tmrtc_data_collection` and
`testing.tmrtc_cartesian_hold_test`. The joint dataset was collected and
converted with `tm7s_teleop_rtrs` (converter commit `bae2ce3`). Only
`tm7s_teleop_rtrs` is on the training server
(`/data/reinaldoyang/tm7s_teleop_rtrs`, for conversion).

On the lab machine, find the joint-mode TMRTC primitives the joint collector
used (mode settings packet, joint target packet, units) and reuse them. Do not
write new protocol code.

### Code that assumes TCP space

The following were verified against the current file:

- **`ObservationSource.capture`**
  - State is built from `feedback.state.base_pose` (mm/deg converted to
    m/rad). Use the measured joints instead (`feedback.state.joints`; check its
    units in the teleop repo; the model needs radians).
  - The gripper state uses `(85 - width) / (85 - 6.5)`. The joint dataset uses
    `(85 - width_mm) / 85` (verified on all 32,994 frames). The old formula
    differs by up to 0.076, so change the span to 85.
- **`CommandFilter`**
  - It converts an absolute TCP pose to mm/deg, clips to the RobotBase
    workspace, locks orientation (`lock_orientation=True`), and rate-limits
    translation and orientation.
  - Replace it with a joint filter: target `measured_joints_now +
    actions[k, :6]`, converted rad to deg, with a fresh, non-stale feedback
    read every tick.
  - Add per-joint position, speed and acceleration limits, and a TCP workspace
    check through forward kinematics.
- **`RolloutRuntime._build_cartesian_setting` / `_start_live_hold` / `_tick`**
  - They send the Cartesian mode settings (`,8,`), build the filter from
    `state.base_pose`, and send `build_tmrtc_pose_target(pose)`. All of these
    need joint-mode equivalents.
- **`RolloutRuntime._request_inference_if_needed` and the loop in `run`**
  - The settle check before inference uses `INFERENCE_SETTLED_POSITION_MM` /
    `INFERENCE_SETTLED_ORIENTATION_DEG`.
  - Live tracking aborts at `TRACKING_ABORT_MM` /
    `MAX_TRACKING_ORIENTATION_ERROR_DEG`.
  - Both use the Cartesian `pose_error`. Use joint-space errors or forward
    kinematics instead.
- **Gripper width**
  - `RolloutGripper` commands 6.5 mm on CLOSE. During joint data collection,
    the commanded widths were exactly 0 mm (closed) and 85 mm (open).
  - Decision (user, 2026-11-20): joint mode commands exactly 0 mm on CLOSE and
    85 mm on OPEN, matching collection.
  - `GRIPPER_CLOSED_WIDTH_MM = 6.5` is also the TCP model's gripper-state
    span, so do not edit it. Give joint mode its own close width (0 mm) and
    state span (85 mm).
  - `_apply_gripper` hysteresis (close `>= 0.70`, open `<= 0.30`) can stay.

### Facts for limit design

These are diagnostics, not safety limits. The newest dataset (currently 1128)
is the reference; update these figures when a newer dataset is collected.

- 1128 action deltas peak at 3.05, 2.96, 3.04, 2.89, 2.48, 2.04 deg for
  joints 1-6 (99.9th percentile 2.92, 2.69, 2.82, 2.68, 1.71, 1.88 deg).
- Each delta is commanded minus measured at the same step: the controller's
  tracking offset, not per-step motion. Do not treat it as a velocity.
- 1128 measured joint speed: 99.9th percentile about 24 deg/s on every
  collection day (joints 1-4 and 6), consistent with a collection limit near
  25 deg/s. Brief peaks reach 30.0, 29.4, 30.0, 29.8, 23.8, 27.9 deg/s for
  joints 1-6. The configured value is not recorded in the dataset; confirm it
  with the user before using it in a controller.
- 1128 state ranges (deg), joints 1-6: 105.7 to 221.4, -42.4 to 38.0,
  -125.9 to -37.9, -22.9 to 49.7, -116.6 to -46.3, 115.9 to 232.1. The
  2026-11-28 episodes widened joints 3, 5 and 6; the 1127 checkpoints saw
  -124.6 to -37.9, -116.3 to -68.0 and 115.9 to 225.1 for those joints.
- Reject or stop on any predicted delta well outside the recorded range instead
  of clipping silently.
- Older data, for its own checkpoint only: 1125 deltas peak at 3.05, 2.55,
  3.04, 2.85, 2.48, 1.93 deg (speed up to about 25 deg/s); 1119 deltas peak at
  2.34, 2.29, 2.33, 2.25, 2.15, 1.61 deg (17 deg/s limit).

### Keep unchanged

- Prediction-only default, `--enable-actuation` plus Enter confirmation, and
  `--hold-only`.
- Stale feedback/camera checks and camera skew check.
- `MAX_JOINT_CHANGE_PER_SAMPLE_DEG` feedback check.
- Inference timeout and stale-result rejection.
- Generation invalidation (X), software stop, and guarded joint home.

### Validation order

1. Prediction-only against the policy server, logging predicted joint targets.
2. Compare those targets with the dataset ranges.
3. `--hold-only` stop test.
4. Live actuation, only with explicit user approval each session.

## Local inference

```bash
uv sync
uv lock --check
uv run python -c "import jax; print(jax.devices())"
# On the shared training server, also set OPENPI_DATA_HOME and
# CUDA_VISIBLE_DEVICES as described in "Training server environment".
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/serve_policy.py \
  policy:checkpoint \
  --policy.config=pi05_tm7s_joint_delta_lora \
  --policy.dir=checkpoints/pi05_tm7s_joint_delta_lora/tm7s_joint_delta_54ep/<step> \
  --port=8000
```

If the PaliGemma tokenizer cannot be downloaded automatically, place
`paligemma_tokenizer.model` at
`$OPENPI_DATA_HOME/big_vision/paligemma_tokenizer.model`.

## Earlier TCP-space work (archived)

- `pi05_tm7s_finetune` (50-episode bowl task) and
  `pi05_tm7s_multitask_finetune` (102-episode multitask) remain in
  `config.py`, but their local datasets, checkpoints, and norm stats were
  deleted.
- The TCP bowl checkpoint (step 9999) is still in the private Hugging Face repo
  `Reinaldoyang/pi05-tm7s-bowl-green-basket`. It uses absolute TCP pose actions
  and is not interchangeable with the joint-space policy.
