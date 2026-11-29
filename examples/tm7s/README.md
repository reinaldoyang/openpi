# Fine-tuning pi0.5 on the TM7S dataset

The `pi05_tm7s_finetune` config is set up for the dataset at:

```text
data/real_50ep_1026/real_robot_data/tm7s_lerobot
```

The dataset was produced with LeRobot 0.4.4 in the v3.0 format. This repository
therefore pins LeRobot 0.4.4 and passes the local dataset root to LeRobot instead
of trying to download `local/tm7s_bowl_green_basket` from the Hub.
The config explicitly uses the PyAV video backend, which was verified to decode
both AV1 camera streams without requiring TorchCodec-compatible system FFmpeg
libraries.

## Data mapping

The pipeline uses the table camera as `base_0_rgb`, the wrist camera as
`left_wrist_0_rgb`, and a masked black image for the unavailable right wrist
camera. The seven state/action values are:

```text
[x_m, y_m, z_m, rx_rad, ry_rad, rz_rad, gripper]
```

The source actions are absolute TCP commands. During training, the first six
pose dimensions are converted to deltas from the current measured TCP state;
the gripper remains absolute. Inference converts the predicted pose deltas back
to absolute TCP commands.

This is a robot/action-space choice, not a requirement of pi0.5. Set
`use_delta_pose_actions=False` in `LeRobotTM7SDataConfig` to train directly on
absolute TCP targets. If this setting changes, recompute normalization stats.

The action horizon is 16 frames, or about 1.07 seconds at 15 Hz. Actions and
state are padded from 7 to pi0.5's 32-dimensional model space after the robot
transforms run.

The fine-tuning config uses LoRA adapters for both the PaliGemma backbone and
the action expert. Base language-model weights are frozen, EMA is disabled, and
the model is replicated across the server's three GPUs (`fsdp_devices=1`) for
data-parallel training with a global batch size of 3. The 64-token input limit
was validated against all 11,698 dataset frames; the longest encoded prompt and
state uses 50 tokens. Increase this limit if inference will use longer prompts.

## Server commands

Run commands from the repository root. If the dataset is elsewhere on the
server, change `root` in `pi05_tm7s_finetune` in
`src/openpi/training/config.py` first.

```bash
uv sync
uv run scripts/compute_norm_stats.py --config-name pi05_tm7s_finetune
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py \
  pi05_tm7s_finetune --exp-name=tm7s_bowl_green_basket --overwrite
```

Do not reuse base-model normalization statistics for this robot. The stats must
be computed after the absolute-to-delta action transform, as the command above
does.

For inference, provide observations using these runtime keys:

```python
observation = {
    "observation/state": tcp_pose_and_gripper,  # float array, shape (7,)
    "observation/image": table_rgb,             # uint8 HWC
    "observation/wrist_image": wrist_rgb,       # uint8 HWC
    "prompt": "Pick up the bowl and place it in the green basket",
}
```

The policy returns `actions` with shape `(16, 7)` in the dataset's absolute TCP
command convention. Apply robot-side safety limits before sending predictions
to the TM controller.

## Offline training-data evaluation

The offline evaluator decodes observations from the local training dataset,
runs the policy without connecting to the robot, and compares its predicted
16-step action chunks with the recorded chunks. Padded actions at episode ends
are excluded. It reports position error in meters, SO(3) geodesic orientation
error, gripper accuracy, per-horizon metrics, and predictions outside the
empirical training-data range.

Evaluate the final LoRA checkpoint on 100 deterministic random frames:

```bash
uv run examples/tm7s/evaluate_offline.py
```

The summary JSON and optional raw prediction NPZ are written under
`eval_results/tm7s_offline/`. To compare the retained 5,000-step checkpoint on
the exact same observations and diffusion noise, keep `--num-samples` and
`--seed` unchanged:

```bash
uv run examples/tm7s/evaluate_offline.py \
  --checkpoint-dir checkpoints/pi05_tm7s_finetune/tm7s_bowl_green_basket_lora/5000
```

For a quick smoke test, use `--num-samples 2`. This evaluation measures how
well the policy imitates recorded training actions. It does not measure task
success, generalization, or closed-loop robot safety; those require held-out
episodes and carefully supervised robot rollouts.

## Guarded RTRS rollout

`rollout.py` uses the verified RTRS/TMRTC, RealSense, guarded-home, workspace,
and Robotiq code in the sibling `~/tm7s_keyboard_teleop` repository. Install
its optional hardware dependencies and run the offline rate/workspace checks:

```bash
uv sync --locked --group tm7s-rollout
uv run --locked --group tm7s-rollout \
  examples/tm7s/rollout.py --self-test
```

`--action-space joint` (the default) runs the current joint-space policy
(`pi05_tm7s_joint_delta_lora`). `--action-space tcp` runs the archived
absolute-TCP models (`pi05_tm7s_finetune`, `pi05_tm7s_multitask_finetune`). The
client and server must use the same action space. A TCP server read as joint
deltas trips the delta guard and stops.

Prediction-only and live policy rollouts need the policy server running in a
separate terminal (it listens on port 8000 by default). For the joint model
downloaded from Hugging Face (`reinaldoyang5/pi05-tm7s-joint-delta-1125-50ep`):

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/serve_policy.py \
  policy:checkpoint \
  --policy.config=pi05_tm7s_joint_delta_1125_lora \
  --policy.dir=checkpoints/pi05_tm7s_joint_delta_1125_lora/tm7s_joint_delta_1125_50ep/hf
```

For the archived TCP bowl model, use `--policy.config=pi05_tm7s_finetune
--policy.dir=checkpoints/pi05_tm7s_finetune/tm7s_bowl_green_basket_lora/9999`
and pass `--action-space tcp` to `rollout.py`.

Server options such as `--port` must come before `policy:checkpoint`, for
example `serve_policy.py --port=8000 policy:checkpoint ...`. If the server runs
on another machine, pass `--policy-host <ip> --policy-port <port>` to
`rollout.py`.

The rollout defaults to prediction-only. It opens TMRTS, both cameras, and the
gripper for observation, but it does not open TMRTC or send robot targets:

```bash
uv run --locked --group tm7s-rollout examples/tm7s/rollout.py
```

`--prompt "<task>"` sets the starting task (default: task 1). While stopped,
the number keys switch to one of the training prompts of the selected action
space (shown in the window and terminal; 4 for joint, 5 for TCP); press `S` to
start with it.

In joint mode, prediction-only still runs every step through the joint guards
(delta, travel, URDF limits, FK workspace), so a guard violation stops the
rollout exactly as it would in live mode. Each chunk prints its peak per-joint
delta and gripper range, and warns if the measured joints are outside the
training data's q01-q99 range.

The focused Pygame window displays the live table and wrist RGB feeds side by
side, continues refreshing them at 15 Hz while policy inference runs in the
background, and uses these controls:

- Number keys: choose the task prompt (ignored while running; press `X` first).
- `S`: start a fresh inference generation.
- `X`: latch stopped, invalidate in-flight inference, and clear the action
  chunk. In live mode it also sends TMRTC Mode-7 stop and requires its
  acknowledgement. During guarded home it aborts the joint motion and returns
  to the stopped rollout GUI; it does not close the program.
- `H` twice within three seconds: in live mode, stop and flush policy work,
  explicitly open the gripper, execute the guarded joint-home trajectory, and
  remain stopped at home. Opening happens before homing and can drop a held
  object, so clear the gripper area first.
- `Up` / `Down`: after an episode stops (`X`, a guard stop, or `H`), tag it
  success / fail. One row per episode (start time, duration, outcome, stop
  reason, prompt, policy steps, settings, and the matching start frames and
  CSV logs) goes to `rollout_logs/episodes.csv`. Episodes not tagged before
  the next `S` or exit are saved as `untagged`. Hold-only runs are not logged.
- `Escape`: stop and exit.

The initial live controller is deliberately stop-and-observe: it holds the
current command while inference runs, executes one bounded 16-action chunk at
15 Hz, decelerates the command target, and then requests a fresh observation.
Translation defaults to 75 mm/s and 300 mm/s²; policy orientation is locked to
the startup orientation. Gripper predictions use hysteresis (close at `>=0.7`,
open at `<=0.3`). The z ceiling is raised 5 mm above the teleop workspace.
Predictions up to 20 mm outside the RobotBase workspace are clipped to its
edge; predictions further outside stop the rollout.

### Joint action space

Joint mode follows the MOXI collector that recorded the joint dataset:

- State is measured `joint_1..joint_6` (rad) plus gripper `(85 - width) / 85`.
- Each action row is a joint delta relative to the joints measured at that
  step. During 15 Hz policy step `k`, every 50 Hz send re-targets
  `measured_joints_now + actions[k, :6]` with fresh TMRTS feedback, so the
  command leads the arm by the delta as in the demos. While a step is live
  the limiter tracks this moving lead without braking toward it (speed,
  acceleration and arm-point caps still apply). When the step ends without a
  new one (for example during inference), every joint decelerates to rest at
  the acceleration cap, never reversing, and holds there.
  In a simulation fitted to the 1125 demos (perfect actions), the old scheme
  (one target per 15 Hz step, 0.1 s settle braking) reached about 35% of
  teleop speed; the current one reaches about 73%.
- Joint runs log every TMRTS reading (`<time>_feedback.csv`: joints, TCP,
  `Joint_Torque` in mNm, `TCP_Force` in N) and, when actuating, every 50 Hz
  send (`<time>_sends.csv`: measured, target, command, live delta, arm-point
  limiting) to `--log-dir` (default `rollout_logs/`, separate from the image
  captures in `rollout_captures/`). Joint mode asks
  TMRTS for `Joint_Torque` and `TCP_Force` on top of the collector's items
  and prints their first values at startup; `--no-tmrts-torque` skips them if
  the controller rejects the names. They are logged only, to build a
  collision threshold from normal runs; no stop uses them yet.
- TMRTC joint mode (S/J) with acceleration time 2000 ms and gain 1. Commands
  stream at 50 Hz (20 ms interval) through a per-joint speed ramp: 25 deg/s,
  about 83 deg/s² (`--max-joint-speed-deg-s`, `--max-joint-accel-deg-s2`).
- As in the collector, each 50 Hz step is also shrunk so the elbow, wrist,
  flange and gripper tip stay below 200 mm/s (`--max-arm-point-speed-mm-s`,
  must be below TMflow's 250 mm/s reduced-speed stop). Without it, five joints
  at 25 deg/s can move the tip at about 500 mm/s. Each chunk report prints how
  many sends the limit slowed.
- The policy still runs at 15 Hz (one action row per 1/15 s). The 50 Hz
  stream only moves the command smoothly toward the current 15 Hz target, and
  runs in its own thread so GUI drawing and inference cannot delay it.
- At startup, one warm-up inference (no robot command) makes the server
  compile the model before `S` can be pressed. Otherwise the first inference
  can exceed the 10 s timeout.
- After each chunk, the next inference starts at once while the command
  keeps moving to the chunk's last target, as in teleop: it waits for neither
  the arm nor a gripper move. `--settle-before-inference` restores the old
  behaviour: let the command land, wait for the gripper, and wait until every
  joint is within 0.2 deg. Each cycle prints
  `Cycle: chunk ..., wait before inference ..., inference ..., total gap ...`.
- `--camera-exposure {sim,auto}` (default `sim`). `sim` applies the fixed
  settings that `~/tm_robot_sim_rei` was tuned to (capture
  `exposure_only_33ms_g40`): exposure option 333 (100 us units), gain 40, auto
  white balance, 60 Hz anti-flicker, on both cameras. The previous options are
  restored on exit. The policy still works with them, although the training
  data used auto exposure. `auto` leaves both RealSense cameras at their
  defaults (auto exposure and white balance), as in the training data.
  `episodes.csv` records the mode per episode.
- `--overlap-steps N` (joint-mode default 3; `0` turns it off) overlaps
  inference with execution. The next
  chunk is requested when N steps of the current chunk remain. When it
  arrives, its first k actions are skipped (k = steps executed since the
  request) and the rest replaces the remaining old actions, so the arm does
  not pause between chunks. Each delta is applied to the joints measured at
  its own step, so switching chunks does not jump the target. Each switch
  prints `Cycle: inference ..., skipped k stale steps, no pause` (or how long
  the arm waited if the chunk arrived too late). Joint mode only.
- Guards (software stop on violation, never silent clipping):
  - any predicted delta above 4 deg (`--max-policy-delta-deg`; recorded
    deltas peak near 2.3 deg);
  - per-joint travel above 90 deg from the joints at `S`
    (`--max-joint-travel-deg`), and the URDF joint limits;
  - FK target TCP outside the collector's RobotBase box (+5 mm): x 220.3..640,
    y -349.9..460.3, z 239.5..500 mm, the box the 1125 data was recorded with
    (`moxi_teleop_live.py`). FK uses the
    URDF in `~/moxi_teleop/tm7s_p1/urdf/tm7s_p1.urdf`, with a TCP offset
    calibrated at startup. Every feedback sample checks FK against the
    measured TCP (10 mm limit);
  - the measured TCP leaving the box;
  - joint tracking error above 8 deg.
- Gripper commands are exactly 0 mm (close) and 85 mm (open), with the same
  hysteresis.

These are PC-side limits, not safety-rated limits.

Commission the `X` path before allowing policy output. With the workspace
clear, RobotBase selected, reduced controller limits active, Play pressed, and
the physical emergency stop accessible, run:

```bash
uv run --locked --group tm7s-rollout examples/tm7s/rollout.py \
  --enable-actuation --hold-only
```

Press Enter at the arming prompt, press `S`, verify that the robot only holds its
freshly measured pose (joints in joint mode), then press `X`. Confirm both the terminal's
`STOPPOL: 00 OK` acknowledgement and that TMflow reports motion control
stopped. Hold-only mode does not require the policy server. Repeat this test
before the first policy rollout.

Only after prediction-only outputs and the hold-only stop test are reviewed,
omit `--hold-only` to permit bounded policy commands. `X` is a software stop,
not a safety-rated emergency stop: it cannot cover a frozen PC, broken network,
or unavailable controller.

## Rollout viewer

A local web page for reviewing rollout episodes (localhost only; nothing is
deployed or uploaded):

```bash
uv run examples/tm7s/rollout_viewer.py   # then open http://127.0.0.1:8770
```

It lists every episode from `rollout_logs/episodes.csv` (outcome, stop reason,
settings) plus older runs split by generation ("no tag"), and shows for each:
the start frames, mean joint speed against teleop, time moving, steps live,
peak deltas/torques/force, and charts of joint positions (measured vs
command), summed joint speed, policy deltas, joint torque and TCP force. Red
shading marks time with no live policy step. **Delete all** removes every CSV
in `rollout_logs/` (including `episodes.csv`) and every start frame in
`rollout_captures/`, after typing `DELETE`; it warns if a rollout is running.
**Delete episode** (on each episode) removes only that episode: its start
frames, its `episodes.csv` row, and its rows in the run's CSV logs; a run
left with no episodes loses its log files too. It refuses while that run is
still being recorded.
`--log-dir`, `--capture-dir` and `--port` override the defaults.
