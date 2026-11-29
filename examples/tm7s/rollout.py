#!/usr/bin/env python3
"""Guarded TM7S policy rollout using the proven RTRS teleoperation interfaces.

The default mode is prediction-only: S starts policy inference and simulated
15 Hz chunk consumption, X invalidates all pending work, and no TMRTC socket is
opened. Live motion additionally requires ``--enable-actuation`` and a single
Enter confirmation. ``--hold-only`` is the first live commissioning mode: S
streams only the freshly measured pose, so X/Mode-7 stop can be tested without
executing policy output.

Hardware/protocol primitives are imported from the sibling
``tm7s_keyboard_teleop`` repository so rollout and data collection use the same
TMRTS parsing, RealSense capture, workspace, guarded home, and Robotiq logic.

``--action-space joint`` (the default) serves ``pi05_tm7s_joint_delta_lora``:
the state is measured joints (rad) plus gripper, and each action row is a
joint delta (rad) relative to the joints measured at that step. Step k
commands ``measured_joints_now + actions[k, :6]`` through TMRTC joint mode
(S/J), streamed at 50 Hz like the MOXI collector. ``--action-space tcp`` keeps
the archived absolute-TCP models working.
"""

from __future__ import annotations

import argparse
from collections import deque
from collections.abc import Sequence
import contextlib
import csv
import dataclasses
import importlib
import math
from pathlib import Path
import socket
import struct
import sys
import threading
import time
from typing import Any, NamedTuple

import numpy as np
from openpi_client import websocket_client_policy
from PIL import Image

DEFAULT_TELEOP_ROOT = Path("/home/reinaldoyang/tm7s_keyboard_teleop")
DEFAULT_ROBOT_IP = "192.168.10.5"
DEFAULT_TABLE_CAMERA = "349222062974"
DEFAULT_WRIST_CAMERA = "349222061475"
# --camera-exposure sim: the fixed RealSense settings of the ~/tm_robot_sim_rei capture
# calibration/manual_exposure/exposure_only_33ms_g40 (its camera_response.json), for both
# cameras: manual exposure option 333 (100 us units), gain 40, auto white balance, 60 Hz
# anti-flicker. The training data was recorded with the camera defaults (auto exposure).
SIM_CAMERA_EXPOSURE_OPTION = 333.0
SIM_CAMERA_GAIN = 40.0
SIM_CAMERA_POWER_LINE_60HZ = 2.0
DEFAULT_PROMPT = "Pick up the bowl and place it in the green basket"
# Exact training prompts of the multitask dataset, selected with keys 1-5.
TASK_PROMPTS = (
    DEFAULT_PROMPT,
    "Pick up the orange cup and place it in the red basket",
    "Pick up the white cup and place it in the red basket",
    "Pick up all the cups and place it in the red basket",
    "Pick up all the bowls and place them in the green basket, and pick up all the cups and place them in the red basket",
)
# The 7 tasks of the newest joint dataset (local/tm7s_joint_delta_1127), exact strings.
# The combined task uses the spelling of 26 of its 30 episodes (capital P in "and Pick").
JOINT_TASK_PROMPTS = (
    "Pick up the bowl and place it in the green basket",
    "Pick up all the bowls and place it in the green basket",
    "Pick up the orange cup and place it in the red basket",
    "Pick up the white cup and place it in the red basket",
    "Pick up the paper cup and place it in the red basket",
    "Pick up all the cups and place it in the red basket",
    "Pick up all the bowls and place it in the green basket and Pick up all the cups and place it in the red basket",
)
DEFAULT_CAPTURE_DIR = Path("rollout_captures")
DEFAULT_LOG_DIR = Path("rollout_logs")  # CSV run logs, kept apart from the image captures

POLICY_RATE_HZ = 15.0
POLICY_HORIZON = 16
# Joint mode requests the next chunk when this many steps remain: the smallest
# overlap that hides the ~0.13 s inference (about 2 steps at 15 Hz). Tested at 4
# on 2026-11-26 (arm live 99.7% of the run); 3 chosen by the user.
DEFAULT_JOINT_OVERLAP_STEPS = 3
CONTROL_INTERVAL_MS = 67  # TMRTC requires an integer interval; approximately 15 Hz.
ACCELERATION_TIME_MS = 2000
GAIN = 1.0

# Linear speed matches the keyboard collector (0.75 mm x 100 Hz = 75 mm/s).
# Acceleration lets the TCP reach full speed within one ~1 s action chunk.
# These are PC-side command limits, not safety-rated limits.
DEFAULT_MAX_LINEAR_SPEED_MM_S = 75.0
DEFAULT_MAX_LINEAR_ACCEL_MM_S2 = 300.0
DEFAULT_MAX_ANGULAR_SPEED_DEG_S = 2.0
DEFAULT_MAX_ANGULAR_ACCEL_DEG_S2 = 10.0

# Extra z allowance beyond the measured workspace bounds. The home pose sits
# at the z ceiling, so tiny predicted lifts would otherwise stop the rollout.
Z_WORKSPACE_TOLERANCE_MM = 0.5
# Policy targets at most this far outside the workspace are clipped to its
# edge. Targets further out still trigger a software stop.
NEAR_MISS_CLIP_MM = 20.0
# Rollout-only raise of the z ceiling. The teleop ceiling already has a 10 mm
# inward margin from tune_workspace_limits, so this keeps 5 mm of that margin.
Z_CEILING_EXTENSION_MM = 5.0
# How far the measured TCP may settle below the z floor. Policy targets are
# clipped at the floor, but the arm can overshoot it by a few mm.
MEASURED_Z_FLOOR_TOLERANCE_MM = 10.0

MAX_FEEDBACK_AGE_SECONDS = 0.25
MAX_CAMERA_AGE_SECONDS = 0.25
MAX_CAMERA_SKEW_SECONDS = 0.10
DEFAULT_INFERENCE_TIMEOUT_SECONDS = 10.0
WARM_UP_TIMEOUT_SECONDS = 300.0
INFERENCE_SETTLED_POSITION_MM = 1.0
INFERENCE_SETTLED_ORIENTATION_DEG = 0.2
TMRTC_ACK_TIMEOUT_SECONDS = 2.0

GRIPPER_OPEN_WIDTH_MM = 85.0
# Matches the teleop close target and the converter, which maps the legacy 6.5 mm
# close to 0 mm. Also sets the state scale: gripper state = (85 - width) / 85.
GRIPPER_CLOSED_WIDTH_MM = 0.0
GRIPPER_OPEN_THRESHOLD = 0.30
GRIPPER_CLOSE_THRESHOLD = 0.70
GRIPPER_COMMAND_TIMEOUT_SECONDS = 15.0
GRIPPER_SPEED = 100
GRIPPER_FORCE = 10

HOME_CONFIRMATION_SECONDS = 3.0

# --- Joint action space -----------------------------------------------------
# TMRTC S/J streaming as in the MOXI collector that recorded the joint dataset
# (~/moxi_teleop/tm7s_moxi_teleop/moxi_teleop_live.py): 50 Hz, 20 ms interval,
# acceleration time 2000 ms, gain 1, a per-joint speed cap reached over a 0.3 s
# ramp, and an arm-point speed limit. These are PC-side command limits, not
# safety-rated limits.
JOINT_COMMAND_RATE_HZ = 50.0
JOINT_CONTROL_INTERVAL_MS = 20
# The 1125 data was collected at 20 deg/s and measured joints peaked near
# 25 deg/s; 25 per user request (2026-11-26).
DEFAULT_MAX_JOINT_SPEED_DEG_S = 25.0
DEFAULT_MAX_JOINT_ACCEL_DEG_S2 = DEFAULT_MAX_JOINT_SPEED_DEG_S / 0.3
# A joint cap alone does not bound Cartesian speed: with five joints near
# 20 deg/s the flange reached ~270 mm/s and TMflow stopped the robot at its
# 250 mm/s reduced-speed limit. As the collector (command_sender.py
# limit_point_speed), each 50 Hz step is shrunk so the elbow, wrist, flange and
# gripper tip stay below this speed. The collector used 200 mm/s.
DEFAULT_MAX_ARM_POINT_SPEED_MM_S = 200.0
TMFLOW_REDUCED_SPEED_LIMIT_MM_S = 250.0
# Gripper fingertip along the flange +z (Robotiq 2F-85 on its coupling), as the collector.
ARM_POINT_TOOL_TIP_MM = (0.0, 0.0, 170.0)
# Near the target, close the gap in about this time. The collector's ramp_track
# uses 0.1 s, but its recorded deltas are already post-ramp commands, so 0.1 s
# here braked a second time (simulated rollout speed 35% of teleop). One send
# period still lands exactly on the target without overshoot.
JOINT_SETTLE_SECONDS = 1.0 / JOINT_COMMAND_RATE_HZ
# A policy step stays live this long past its scheduled end, so the next step
# (applied by the main loop a few ms late) replaces it without a stop in
# between. Before this, 747 of 3268 steps expired 20-40 ms early and briefly
# braked the arm (2026-11-26 logs, 10% of rollout time).
JOINT_STEP_EXPIRY_GRACE_SECONDS = 0.05
# Recorded deltas peak at 1.6-2.3 deg per joint. A larger predicted delta stops
# the rollout instead of being clipped.
DEFAULT_MAX_POLICY_DELTA_DEG = 4.0
# Per-joint travel allowed from the joints measured when S was pressed (the
# collector's --max-delta default).
DEFAULT_MAX_JOINT_TRAVEL_DEG = 90.0
JOINT_INFERENCE_SETTLED_DEG = 0.2
JOINT_TRACKING_ABORT_DEG = 8.0  # collector paused at 8 deg and aborted at 12 deg
JOINT_SEND_GAP_WARNING_SECONDS = 0.040
# Measured-TCP box of the MOXI collector (moxi_teleop_live.py, RobotBase, mm),
# the box all 50 episodes of the 1125 data were recorded with (user, 2026-11-26).
# Those demos span x 243.6..636.9, y -280.6..436.3, z 265.9..449.1 mm (the
# collector checked only the measured TCP).
JOINT_WORKSPACE_MIN_ROBOTBASE_MM = (220.29183959960938, -349.865966796875, 239.51666259765625)
JOINT_WORKSPACE_MAX_ROBOTBASE_MM = (640.0, 460.3358459472656, 500.0)
# Allowance for FK-predicted target TCPs (FK error is ~3 mm).
JOINT_TARGET_WORKSPACE_TOLERANCE_MM = 5.0
FK_MAX_RESIDUAL_MM = 10.0
# Joint origins (xyz m, rpy rad) of joint_1..joint_6 from
# ~/moxi_teleop/tm7s_p1/urdf/tm7s_p1.urdf; every axis is +z. FK of measured
# joints matched TMRTS Coord_Base_Tool within ~3 mm at two poses.
TM7S_URDF_JOINT_ORIGINS = (
    ((0.0, 0.0, 0.1484), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-math.pi / 2, -math.pi / 2, 0.0)),
    ((0.329, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.298, 0.0, -0.1478), (0.0, 0.0, math.pi / 2)),
    ((0.0, -0.1315, 0.0), (math.pi / 2, 0.0, 0.0)),
    ((0.0, -0.13495, 0.0), (math.pi / 2, 0.0, 0.0)),
)
TM7S_URDF_JOINT_LIMIT_DEG = (360.0, 360.0, math.degrees(2.652900463031381), 360.0, 360.0, 360.0)
# Diagnostics only: q01/q99 of observation.state joints in the norm stats of the
# newest dataset, 1125 (pi05_tm7s_joint_delta_1125_lora checkpoint assets), in deg.
JOINT_DATASET_STATE_Q01_DEG = (119.71, -29.77, -116.46, -10.76, -104.56, 149.96)
JOINT_DATASET_STATE_Q99_DEG = (212.92, 23.72, -59.48, 29.06, -75.26, 201.10)
JOINT_DATASET_RANGE_WARNING_DEG = 5.0

GUI_WIDTH = 1280
GUI_HEIGHT = 720
GUI_PREVIEW_WIDTH = 600
GUI_PREVIEW_HEIGHT = 450
GUI_PREVIEW_Y = 42
GUI_TABLE_X = 30
GUI_WRIST_X = 650
GUI_PREVIEW_RATE_HZ = 15.0


class CameraExposure:
    """Apply the sim's fixed exposure to both RealSense color sensors and restore the
    previous options on close. ``auto`` leaves the cameras untouched (the old behaviour)."""

    def __init__(self, rs: Any, cameras: Any, mode: str) -> None:
        self.rs = rs
        self.mode = mode
        self.saved: list[tuple[str, Any, dict[Any, float]]] = []
        self.sensors = {
            stream.role: stream._pipeline.get_active_profile().get_device().first_color_sensor()
            for stream in (cameras.table, cameras.wrist)
        }

    def apply(self) -> None:
        o = self.rs.option
        for role, sensor in self.sensors.items():
            if self.mode == "auto":
                if not sensor.get_option(o.enable_auto_exposure) or not sensor.get_option(o.enable_auto_white_balance):
                    print(f"WARNING: {role} camera has manual exposure or white balance left on the device; "
                          "the training data used auto. Replug the camera to reset it.")
                continue
            options = (o.power_line_frequency, o.enable_auto_white_balance, o.gain, o.exposure, o.enable_auto_exposure)
            self.saved.append((role, sensor, {opt: sensor.get_option(opt) for opt in options}))
            sensor.set_option(o.power_line_frequency, SIM_CAMERA_POWER_LINE_60HZ)
            sensor.set_option(o.enable_auto_white_balance, 1)
            sensor.set_option(o.enable_auto_exposure, 0)
            sensor.set_option(o.exposure, SIM_CAMERA_EXPOSURE_OPTION)
            sensor.set_option(o.gain, SIM_CAMERA_GAIN)
            print(f"{role} camera: sim exposure, exposure {sensor.get_option(o.exposure):.0f} (x100 us), "
                  f"gain {sensor.get_option(o.gain):.0f}, auto white balance, 60 Hz anti-flicker")

    def restore(self) -> None:
        o = self.rs.option
        for role, sensor, values in self.saved:
            # Exposure and gain while still manual, then the saved auto modes.
            for opt in (o.exposure, o.gain, o.enable_auto_exposure, o.enable_auto_white_balance, o.power_line_frequency):
                with contextlib.suppress(Exception):
                    sensor.set_option(opt, values[opt])
            print(f"{role} camera: exposure settings restored")
        self.saved = []


class HardwareModules(NamedTuple):
    xyz: Any
    collection: Any
    hold: Any
    joint: Any


def load_hardware_modules(root: Path) -> HardwareModules:
    """Load the verified teleoperation implementation from its repository."""
    root = root.expanduser().resolve()
    if not (root / "teleoperation" / "tmrtc_data_collection.py").is_file():
        raise RuntimeError(f"TM7S teleoperation repository not found at {root}")
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    return HardwareModules(
        importlib.import_module("teleoperation.tmrtc_cartesian_xyz_teleop"),
        importlib.import_module("teleoperation.tmrtc_data_collection"),
        importlib.import_module("testing.tmrtc_cartesian_hold_test"),
        importlib.import_module("testing.tmrtc_joint_hold_test"),
    )


def rollout_workspace_max(modules: HardwareModules) -> tuple[float, float, float]:
    x_max, y_max, z_max = modules.xyz.WORKSPACE_MAX_ROBOTBASE_MM
    return (x_max, y_max, z_max + Z_CEILING_EXTENSION_MM)


def clamp_norm(vector: np.ndarray, maximum: float) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    if norm <= maximum or norm == 0.0:
        return vector
    return vector * (maximum / norm)


@dataclasses.dataclass
class VectorRateLimiter:
    """Limit vector-valued target speed and command acceleration."""

    value: np.ndarray
    max_speed: float
    max_acceleration: float
    velocity: np.ndarray = dataclasses.field(init=False)

    def __post_init__(self) -> None:
        self.value = np.asarray(self.value, dtype=np.float64).copy()
        if self.value.ndim != 1 or not np.all(np.isfinite(self.value)):
            raise ValueError("rate-limiter value must be a finite vector")
        if self.max_speed <= 0.0 or self.max_acceleration <= 0.0:
            raise ValueError("speed and acceleration limits must be positive")
        self.velocity = np.zeros_like(self.value)

    def step(self, target: Sequence[float], dt: float) -> np.ndarray:
        target_array = np.asarray(target, dtype=np.float64)
        if target_array.shape != self.value.shape or not np.all(np.isfinite(target_array)):
            raise ValueError("rate-limiter target has invalid shape or values")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("rate-limiter timestep must be positive")

        delta = target_array - self.value
        distance = float(np.linalg.norm(delta))
        if distance <= 1e-12:
            desired_velocity = np.zeros_like(self.velocity)
        else:
            direction = delta / distance
            stopping_speed = math.sqrt(2.0 * self.max_acceleration * distance)
            desired_speed = min(self.max_speed, distance / dt, stopping_speed)
            desired_velocity = direction * desired_speed

        velocity_delta = clamp_norm(
            desired_velocity - self.velocity,
            self.max_acceleration * dt,
        )
        next_velocity = clamp_norm(self.velocity + velocity_delta, self.max_speed)
        step = next_velocity * dt
        self.value += step
        self.velocity = next_velocity
        return self.value.copy()

    def hold(self) -> None:
        self.velocity.fill(0.0)

    def decelerate(self, dt: float) -> np.ndarray:
        """Bring command velocity to zero without an ordinary-mode jump."""
        velocity_delta = clamp_norm(-self.velocity, self.max_acceleration * dt)
        self.velocity += velocity_delta
        self.value += self.velocity * dt
        return self.value.copy()

    @property
    def stationary(self) -> bool:
        return float(np.linalg.norm(self.velocity)) <= 1e-9


@dataclasses.dataclass(frozen=True)
class SafetyConfig:
    workspace_min_mm: tuple[float, float, float]
    workspace_max_mm: tuple[float, float, float]
    max_linear_speed_mm_s: float
    max_linear_accel_mm_s2: float
    max_angular_speed_deg_s: float
    max_angular_accel_deg_s2: float
    lock_orientation: bool = True

    def validate_target(self, pose_mm_deg: Sequence[float], *, measured: bool = False) -> None:
        pose = np.asarray(pose_mm_deg, dtype=np.float64)
        if pose.shape != (6,) or not np.all(np.isfinite(pose)):
            raise RuntimeError("policy produced a non-finite or non-6D TCP target")
        floor_tolerance = MEASURED_Z_FLOOR_TOLERANCE_MM if measured else Z_WORKSPACE_TOLERANCE_MM
        low_tolerance = (0.0, 0.0, floor_tolerance)
        high_tolerance = (0.0, 0.0, Z_WORKSPACE_TOLERANCE_MM)
        if any(
            pose[axis] < self.workspace_min_mm[axis] - low_tolerance[axis]
            or pose[axis] > self.workspace_max_mm[axis] + high_tolerance[axis]
            for axis in range(3)
        ):
            raise RuntimeError(
                ("measured TCP pose" if measured else "policy target")
                + " is outside the configured RobotBase workspace: "
                + np.array2string(pose[:3], precision=3)
                + " mm"
            )

    def clip_near_miss(self, pose_mm_deg: Sequence[float]) -> tuple[np.ndarray, bool]:
        """Clip positions within NEAR_MISS_CLIP_MM outside the box to its edge."""
        pose = np.asarray(pose_mm_deg, dtype=np.float64).copy()
        low = np.asarray(self.workspace_min_mm)
        high = np.asarray(self.workspace_max_mm)
        if pose.shape != (6,) or not np.all(np.isfinite(pose)):
            return pose, False
        if np.any(pose[:3] < low - NEAR_MISS_CLIP_MM) or np.any(pose[:3] > high + NEAR_MISS_CLIP_MM):
            return pose, False  # Too far out; validate_target() will stop the rollout.
        clipped = np.clip(pose[:3], low, high)
        changed = bool(np.any(clipped != pose[:3]))
        pose[:3] = clipped
        return pose, changed


class CommandFilter:
    """Convert policy actions and enforce command-space rate limits."""

    def __init__(self, start_pose_mm_deg: Sequence[float], safety: SafetyConfig) -> None:
        start = np.asarray(start_pose_mm_deg, dtype=np.float64)
        if start.shape != (6,) or not np.all(np.isfinite(start)):
            raise ValueError("start pose must contain six finite values")
        self.safety = safety
        self._last_clip_print = 0.0
        self.fixed_orientation = start[3:].copy()
        self.translation = VectorRateLimiter(
            start[:3],
            safety.max_linear_speed_mm_s,
            safety.max_linear_accel_mm_s2,
        )
        self.orientation = VectorRateLimiter(
            start[3:],
            safety.max_angular_speed_deg_s,
            safety.max_angular_accel_deg_s2,
        )

    @property
    def pose(self) -> tuple[float, ...]:
        return (*self.translation.value, *self.orientation.value)

    def step(self, policy_action: Sequence[float], dt: float) -> tuple[tuple[float, ...], float]:
        action = np.asarray(policy_action, dtype=np.float64)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            raise RuntimeError("policy action must contain seven finite values")
        target = np.concatenate([action[:3] * 1000.0, np.rad2deg(action[3:6])])
        if self.safety.lock_orientation:
            target[3:] = self.fixed_orientation
        raw_position = target[:3].copy()
        target, clipped = self.safety.clip_near_miss(target)
        if clipped and time.monotonic() - self._last_clip_print >= 1.0:
            self._last_clip_print = time.monotonic()
            print(
                "Clipped near-miss policy target "
                + np.array2string(raw_position, precision=3)
                + " -> "
                + np.array2string(target[:3], precision=3)
                + " mm"
            )
        self.safety.validate_target(target)
        translation = self.translation.step(target[:3], dt)
        orientation = self.orientation.step(target[3:], dt)
        command = (*translation, *orientation)
        self.safety.validate_target(command)
        return command, float(action[6])

    def hold(self) -> None:
        self.translation.hold()
        self.orientation.hold()

    def decelerate(self, dt: float) -> tuple[float, ...]:
        translation = self.translation.decelerate(dt)
        orientation = self.orientation.decelerate(dt)
        command = (*translation, *orientation)
        self.safety.validate_target(command)
        return command

    @property
    def stationary(self) -> bool:
        return self.translation.stationary and self.orientation.stationary


class JointRateLimiter:
    """Per-joint speed-ramped tracker, a vector port of the collector's ramp_track.

    Speed changes by at most ``max_acceleration * dt`` per step, never exceeds
    ``max_speed``, and brakes early enough to land exactly on the target.
    """

    def __init__(self, value: Sequence[float], max_speed: float, max_acceleration: float) -> None:
        self.value = np.asarray(value, dtype=np.float64).copy()
        if self.value.shape != (6,) or not np.all(np.isfinite(self.value)):
            raise ValueError("joint rate-limiter value must contain six finite values")
        if max_speed <= 0.0 or max_acceleration <= 0.0:
            raise ValueError("joint speed and acceleration limits must be positive")
        self.max_speed = max_speed
        self.max_acceleration = max_acceleration
        self.velocity = np.zeros(6)

    def step(self, target: Sequence[float], dt: float, *, track: bool = False) -> np.ndarray:
        """Advance one step toward ``target``.

        ``track=True`` is for a moving lead target (a live policy step): skip
        the brake-to-arrive term, which with a lead of ~0.5 deg would hold the
        speed far below the demos'. Speed and acceleration stay capped.
        """
        target_array = np.asarray(target, dtype=np.float64)
        if target_array.shape != (6,) or not np.all(np.isfinite(target_array)):
            raise ValueError("joint rate-limiter target has invalid shape or values")
        if not math.isfinite(dt) or dt <= 0.0:
            raise ValueError("joint rate-limiter timestep must be positive")
        error = target_array - self.value
        magnitude = np.abs(error)
        terms = [np.full(6, self.max_speed), magnitude / JOINT_SETTLE_SECONDS]
        if not track:
            terms.append(np.sqrt(2.0 * self.max_acceleration * magnitude))
        wanted = np.sign(error) * np.minimum.reduce(terms)
        max_change = self.max_acceleration * dt
        self.velocity += np.clip(wanted - self.velocity, -max_change, max_change)
        self.value += self.velocity * dt
        landed = (np.abs(target_array - self.value) < 1e-4) & (np.abs(self.velocity) <= max_change)
        self.value[landed] = target_array[landed]
        self.velocity[landed] = 0.0
        return self.value.copy()

    def hold(self) -> None:
        self.velocity.fill(0.0)

    def stopping_point(self) -> np.ndarray:
        """Where each joint comes to rest decelerating at the acceleration cap."""
        return self.value + self.velocity * np.abs(self.velocity) / (2.0 * self.max_acceleration)

    def decelerate(self, dt: float) -> np.ndarray:
        """Slow every joint toward rest at the acceleration cap; never reverses."""
        speed = np.maximum(np.abs(self.velocity) - self.max_acceleration * dt, 0.0)
        self.velocity = np.sign(self.velocity) * speed
        self.value += self.velocity * dt
        return self.value.copy()

    @property
    def stationary(self) -> bool:
        return bool(np.all(self.velocity == 0.0))


def _rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.asarray(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ]
    )


def link_transforms(joints_deg: Sequence[float]) -> list[np.ndarray]:
    """URDF forward kinematics: 4x4 base-to-link_1..link_6 transforms in mm."""
    transform = np.eye(4)
    transforms = []
    for (xyz, rpy), joint in zip(TM7S_URDF_JOINT_ORIGINS, np.radians(joints_deg), strict=True):
        origin = np.eye(4)
        origin[:3, :3] = _rpy_matrix(*rpy)
        origin[:3, 3] = np.asarray(xyz) * 1000.0
        rotation = np.eye(4)
        rotation[:3, :3] = _rpy_matrix(0.0, 0.0, float(joint))
        transform = transform @ origin @ rotation
        transforms.append(transform)
    return transforms


def flange_transform(joints_deg: Sequence[float]) -> np.ndarray:
    """URDF forward kinematics: 4x4 base-to-flange transform in mm."""
    return link_transforms(joints_deg)[-1]


def arm_points_mm(joints_deg: Sequence[float]) -> np.ndarray:
    """RobotBase positions (mm) of the elbow (link_3), wrist (link_4, link_5),
    flange (link_6) and gripper tip: the collector's speed-limited points."""
    links = link_transforms(joints_deg)
    tip = links[-1][:3, 3] + links[-1][:3, :3] @ np.asarray(ARM_POINT_TOOL_TIP_MM)
    return np.asarray([link[:3, 3] for link in links[2:]] + [tip])


class JointKinematics:
    """FK with a TCP offset calibrated against TMRTS at startup."""

    def __init__(self, tcp_offset_flange_mm: Sequence[float]) -> None:
        self.tcp_offset_flange_mm = np.asarray(tcp_offset_flange_mm, dtype=np.float64)

    @classmethod
    def calibrate(cls, joints_deg: Sequence[float], base_pose_mm_deg: Sequence[float]) -> JointKinematics:
        flange = flange_transform(joints_deg)
        offset = flange[:3, :3].T @ (np.asarray(base_pose_mm_deg[:3], dtype=np.float64) - flange[:3, 3])
        return cls(offset)

    def tcp_mm(self, joints_deg: Sequence[float]) -> np.ndarray:
        flange = flange_transform(joints_deg)
        return flange[:3, 3] + flange[:3, :3] @ self.tcp_offset_flange_mm

    def check_measured(self, joints_deg: Sequence[float], base_pose_mm_deg: Sequence[float]) -> float:
        residual = float(np.linalg.norm(self.tcp_mm(joints_deg) - np.asarray(base_pose_mm_deg[:3])))
        if residual > FK_MAX_RESIDUAL_MM:
            raise RuntimeError(
                f"FK disagrees with measured TCP by {residual:.1f} mm (limit {FK_MAX_RESIDUAL_MM:.1f} mm)"
            )
        return residual


@dataclasses.dataclass(frozen=True)
class JointSafetyConfig:
    max_speed_deg_s: float
    max_accel_deg_s2: float
    max_policy_delta_deg: float
    max_travel_deg: float
    max_arm_point_speed_mm_s: float

    def validate_delta(self, delta_deg: np.ndarray) -> None:
        worst = int(np.argmax(np.abs(delta_deg)))
        if abs(delta_deg[worst]) > self.max_policy_delta_deg:
            raise RuntimeError(
                f"policy joint delta J{worst + 1}={delta_deg[worst]:.2f} deg exceeds "
                f"{self.max_policy_delta_deg:.1f} deg (recorded deltas peak near 2.3 deg; "
                "is the server running the joint-space config?)"
            )

    def validate_joints(self, joints_deg: np.ndarray, start_joints_deg: np.ndarray) -> None:
        for index, (joint, start, limit) in enumerate(
            zip(joints_deg, start_joints_deg, TM7S_URDF_JOINT_LIMIT_DEG, strict=True)
        ):
            if abs(joint) > limit:
                raise RuntimeError(f"J{index + 1} target {joint:.2f} deg exceeds the URDF limit {limit:.1f} deg")
            if abs(joint - start) > self.max_travel_deg:
                raise RuntimeError(
                    f"J{index + 1} target {joint:.2f} deg is more than {self.max_travel_deg:.1f} deg "
                    f"from its start {start:.2f} deg"
                )


class JointCommandFilter:
    """Turn step-wise joint-delta actions into rate-limited S/J joint targets."""

    def __init__(
        self,
        start_joints_deg: Sequence[float],
        safety: SafetyConfig,
        joint_safety: JointSafetyConfig,
        kinematics: JointKinematics,
    ) -> None:
        self.start = np.asarray(start_joints_deg, dtype=np.float64).copy()
        if self.start.shape != (6,) or not np.all(np.isfinite(self.start)):
            raise ValueError("start joints must contain six finite values")
        self.safety = safety
        self.joint_safety = joint_safety
        self.kinematics = kinematics
        self.target = self.start.copy()
        self.limiter = JointRateLimiter(self.start, joint_safety.max_speed_deg_s, joint_safety.max_accel_deg_s2)
        self.arm_points = arm_points_mm(self.start)
        self.limited_steps = 0  # steps slowed by the arm-point speed limit
        # Current policy step's delta (deg) and when it expires (monotonic s).
        # While live, every 50 Hz send re-targets measured_now + delta.
        self.delta: np.ndarray | None = None
        self.delta_until = 0.0
        self.stopping = False  # an expired step is decelerating to rest

    @property
    def joints(self) -> tuple[float, ...]:
        return tuple(self.limiter.value)

    def validate(self, joints_deg: np.ndarray) -> np.ndarray:
        """Check joint limits, travel, and the FK-predicted TCP; return the TCP (mm)."""
        if joints_deg.shape != (6,) or not np.all(np.isfinite(joints_deg)):
            raise RuntimeError("joint target must contain six finite values")
        self.joint_safety.validate_joints(joints_deg, self.start)
        tcp = self.kinematics.tcp_mm(joints_deg)
        low = np.asarray(self.safety.workspace_min_mm) - JOINT_TARGET_WORKSPACE_TOLERANCE_MM
        high = np.asarray(self.safety.workspace_max_mm) + JOINT_TARGET_WORKSPACE_TOLERANCE_MM
        if np.any(tcp < low) or np.any(tcp > high):
            raise RuntimeError(
                "FK of the joint target is outside the RobotBase workspace: "
                + np.array2string(tcp, precision=1)
                + " mm"
            )
        return tcp

    def set_target_from_action(
        self, policy_action: Sequence[float], measured_joints_deg: Sequence[float], until: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Return (target joints deg, target TCP mm, gripper value).

        Until monotonic time ``until``, ``refresh_target`` keeps re-targeting
        the freshly measured joints plus this delta.
        """
        action = np.asarray(policy_action, dtype=np.float64)
        if action.shape != (7,) or not np.all(np.isfinite(action)):
            raise RuntimeError("policy action must contain seven finite values")
        delta = np.rad2deg(action[:6])
        self.joint_safety.validate_delta(delta)
        target = np.asarray(measured_joints_deg, dtype=np.float64) + delta
        tcp = self.validate(target)
        self.target = target
        self.delta = delta
        self.delta_until = until
        self.stopping = False
        return target, tcp, float(action[6])

    def refresh_target(self, measured_joints_deg: Sequence[float], now: float) -> None:
        """Re-target measured_now + the current step's delta, as the demos'
        command led the measured joints by the delta at every 50 Hz send.
        When the step expires every joint decelerates to rest at the
        acceleration cap (no reversal) and then holds, so the arm cannot keep
        creeping while the next chunk is inferred."""
        if self.delta is None:
            return
        if now >= self.delta_until:
            self.delta = None
            self.stopping = True
            stop = self.limiter.stopping_point()
            self.validate(stop)  # the guards must accept where the arm will come to rest
            self.target = stop
            return
        target = np.asarray(measured_joints_deg, dtype=np.float64) + self.delta
        self.validate(target)
        self.target = target

    def step(self, dt: float) -> tuple[float, ...]:
        previous = self.limiter.value.copy()
        if self.stopping:
            command = self.limiter.decelerate(dt)
            if self.limiter.stationary:
                self.stopping = False
                self.target = command.copy()
        else:
            command = self.limiter.step(self.target, dt, track=self.delta is not None)
        points = arm_points_mm(command)
        fastest = float(np.max(np.linalg.norm(points - self.arm_points, axis=1))) / dt
        if fastest > self.joint_safety.max_arm_point_speed_mm_s:
            # As the collector: shrink the step and the ramp velocity by the same factor.
            scale = self.joint_safety.max_arm_point_speed_mm_s / fastest
            command = previous + (command - previous) * scale
            self.limiter.value = command.copy()
            self.limiter.velocity *= scale
            points = arm_points_mm(command)
            self.limited_steps += 1
        self.validate(command)
        self.arm_points = points
        return tuple(command)

    def hold(self) -> None:
        self.limiter.hold()
        self.target = self.limiter.value.copy()
        self.delta = None
        self.stopping = False

    @property
    def stationary(self) -> bool:
        return (
            self.delta is None
            and not self.stopping
            and self.limiter.stationary
            and bool(np.array_equal(self.limiter.value, self.target))
        )


class FeedbackSnapshot(NamedTuple):
    state: Any
    monotonic_ns: int


# Extra TMRTS items streamed in joint mode for collision analysis. Names from
# Techman's data table: Joint_Torque is float[6] in mNm, TCP_Force float[3] in N
# (EtherNet/IP I/O table). Logged only; no stop uses them yet.
TMRTS_TORQUE_ITEMS = (b"Joint_Torque", b"TCP_Force")
TMRTS_TORQUE_ITEM_SIZES = {b"Joint_Torque": 6, b"TCP_Force": 3}


def send_rollout_tmrts_setup(sock: socket.socket, modules: HardwareModules, extra_items: Sequence[bytes]) -> None:
    """The collector's TMRTS setup (50 Hz, its stream items) plus ``extra_items``."""
    hold = modules.hold
    items = (*hold.STREAM_ITEMS, *extra_items)
    item_data = b"".join(struct.pack("<H", len(name)) + name for name in items)
    for command in (
        hold.build_tmrts_packet(b"2,8," + struct.pack("<f", hold.TMRTS_FREQUENCY_HZ)),
        hold.build_tmrts_packet(b"1,9," + item_data),
        hold.build_tmrts_packet(b"2,7,1"),
    ):
        sock.sendall(command)


def decode_extra_items(
    modules: HardwareModules, packet: bytes, names: Sequence[bytes]
) -> dict[bytes, tuple[float, ...]]:
    """Float values of ``names`` in a TMRTS stream packet (missing names are left out)."""
    _, data, checksum_ok = modules.hold.unpack_outer_packet(packet)
    if not checksum_ok:
        return {}
    _, mode, content = data.split(b",", 2)
    if mode != b"1":
        return {}
    items = modules.hold.parse_stream_items(content)
    values = {}
    for name in names:
        value = items.get(name)
        if value is not None and len(value) == 4 * TMRTS_TORQUE_ITEM_SIZES[name]:
            values[name] = struct.unpack(f"<{len(value) // 4}f", value)
    return values


class JointRunLog:
    """CSV logs for live joint rollouts: every TMRTS reading and every 50 Hz
    S/J send, timestamped with time.monotonic() seconds, for offline speed
    and tracking analysis."""

    def __init__(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.feedback_path = directory / f"{stamp}_feedback.csv"
        self.sends_path = directory / f"{stamp}_sends.csv"
        self.feedback = self.feedback_path.open("w", encoding="utf-8", buffering=1 << 16)
        self.sends = self.sends_path.open("w", encoding="utf-8", buffering=1 << 16)

        def cols(prefix: str) -> str:
            return ",".join(f"{prefix}_j{i}" for i in range(1, 7))

        self.feedback.write(
            f"t_s,{cols('meas')},tcp_x_mm,tcp_y_mm,tcp_z_mm,{cols('torque_mNm')},"
            "tcp_force_x_N,tcp_force_y_N,tcp_force_z_N\n"
        )
        self.sends.write(
            f"t_s,generation,step,live,limited,feedback_age_ms,{cols('meas')},{cols('target')},"
            f"{cols('cmd')},{cols('delta')}\n"
        )

    def close(self) -> None:
        self.feedback.close()
        self.sends.close()


class EpisodeLog:
    """One row per rollout episode (S to stop) in ``episodes.csv``, tagged by the
    operator with Up (success) or Down (fail); untagged episodes are kept."""

    FIELDS = (
        "start_time",
        "duration_s",
        "outcome",
        "stop_reason",
        "prompt",
        "policy_steps",
        "start_t_s",
        "end_t_s",
        "generation",
        "action_space",
        "actuation",
        "overlap_steps",
        "max_joint_speed_deg_s",
        "max_arm_point_speed_mm_s",
        "start_frames",
        "feedback_log",
        "sends_log",
        "camera_exposure",
    )

    def __init__(self, directory: Path, settings: dict[str, Any]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "episodes.csv"
        self.settings = settings
        self.pending: dict[str, Any] | None = None  # ended or running, not yet written
        if not self.path.exists():
            with self.path.open("w", encoding="utf-8", newline="") as file:
                csv.writer(file).writerow(self.FIELDS)
        else:  # files from before a column was appended: extend the header, old rows read as empty
            lines = self.path.read_text(encoding="utf-8").splitlines(keepends=True)
            header = next(csv.reader(lines[:1]), [])
            if header != list(self.FIELDS) and list(self.FIELDS[: len(header)]) == header:
                lines[0] = ",".join(self.FIELDS) + "\n"
                self.path.write_text("".join(lines), encoding="utf-8")

    def begin(self, *, generation: int, prompt: str, steps: int, start_frames: str) -> None:
        self.flush_untagged()
        self.pending = {
            **self.settings,
            "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "start_t_s": f"{time.monotonic():.3f}",
            "generation": generation,
            "prompt": prompt,
            "start_frames": start_frames,
            "_start_steps": steps,
        }

    def end(self, reason: str, steps: int) -> None:
        """Record the first stop of the running episode (later stops keep it)."""
        if self.pending is None or "end_t_s" in self.pending:
            return
        now = time.monotonic()
        self.pending["end_t_s"] = f"{now:.3f}"
        self.pending["duration_s"] = f"{now - float(self.pending['start_t_s']):.1f}"
        self.pending["stop_reason"] = reason
        self.pending["policy_steps"] = steps - self.pending["_start_steps"]
        print(f"Episode ended ({reason}); press Up for SUCCESS or Down for FAIL in the rollout window.")

    @property
    def awaiting_tag(self) -> bool:
        return self.pending is not None and "end_t_s" in self.pending

    def tag(self, outcome: str) -> bool:
        if not self.awaiting_tag:
            return False
        self._write(outcome)
        return True

    def flush_untagged(self) -> None:
        if self.pending is not None and "end_t_s" in self.pending:
            self._write("untagged")
        self.pending = None

    def _write(self, outcome: str) -> None:
        assert self.pending is not None
        row = {**self.pending, "outcome": outcome}
        with self.path.open("a", encoding="utf-8", newline="") as file:
            csv.writer(file).writerow([row.get(field, "") for field in self.FIELDS])
        print(f"Episode tagged {outcome.upper()} in {self.path}")
        self.pending = None


class FeedbackReceiver:
    """Own TMRTS reads in a background thread and retain the newest state."""

    def __init__(
        self,
        sock: socket.socket,
        modules: HardwareModules,
        initial_state: Any,
        safety: SafetyConfig,
        kinematics: JointKinematics | None = None,
        log: JointRunLog | None = None,
        extra_items: Sequence[bytes] = (),
    ) -> None:
        self.sock = sock
        self.modules = modules
        self.safety = safety
        self.kinematics = kinematics
        self.log = log
        self.extra_items = tuple(extra_items)
        self.latest_extra: dict[bytes, tuple[float, ...]] = {}
        self._latest = FeedbackSnapshot(initial_state, time.monotonic_ns())
        self._previous_state = initial_state
        self._error: str | None = None
        self._buffer = b""
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("feedback receiver already started")
        self.sock.settimeout(0.1)
        self._thread = threading.Thread(target=self._run, name="tmrts-feedback", daemon=False)
        self._thread.start()

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    chunk = self.sock.recv(4096)
                except TimeoutError:
                    continue
                if not chunk:
                    raise ConnectionError("robot closed the TMRTS connection")
                self._buffer += chunk
                packets, self._buffer = self.modules.xyz.extract_complete_packets(self._buffer)
                for packet in packets:
                    if not packet.startswith(b"$TMRTS,"):
                        continue
                    state = self.modules.hold.decode_state_packet(packet)
                    if state is None:
                        continue
                    self.modules.hold.check_robot_base(state)
                    self.safety.validate_target(state.base_pose, measured=True)
                    if self.kinematics is not None:
                        self.kinematics.check_measured(state.joints, state.base_pose)
                    joint_change = max(
                        abs(actual - previous)
                        for actual, previous in zip(
                            state.joints,
                            self._previous_state.joints,
                            strict=True,
                        )
                    )
                    if joint_change > self.modules.xyz.MAX_JOINT_CHANGE_PER_SAMPLE_DEG:
                        raise RuntimeError(
                            "sudden joint feedback change exceeded "
                            f"{self.modules.xyz.MAX_JOINT_CHANGE_PER_SAMPLE_DEG:.1f} deg/sample "
                            f"({joint_change:.3f} deg)"
                        )
                    self._previous_state = state
                    received_ns = time.monotonic_ns()
                    with self._lock:
                        self._latest = FeedbackSnapshot(state, received_ns)
                    extra = decode_extra_items(self.modules, packet, self.extra_items) if self.extra_items else {}
                    if extra:
                        with self._lock:
                            self.latest_extra = extra
                    if self.log is not None:
                        fields = [f"{v:.5f}" for v in (*state.joints, *state.base_pose[:3])]
                        for name in TMRTS_TORQUE_ITEMS:
                            values = extra.get(name)
                            size = TMRTS_TORQUE_ITEM_SIZES[name]
                            fields += [f"{v:.3f}" for v in values] if values else [""] * size
                        self.log.feedback.write(f"{received_ns / 1e9:.6f}," + ",".join(fields) + "\n")
        except Exception as exc:
            with self._lock:
                self._error = f"TMRTS feedback failed: {exc}"
            self._stop.set()

    def peek(self) -> FeedbackSnapshot:
        """Newest state without the freshness check (for logging only)."""
        with self._lock:
            return self._latest

    def snapshot(self, max_age_seconds: float = MAX_FEEDBACK_AGE_SECONDS) -> FeedbackSnapshot:
        with self._lock:
            latest = self._latest
            error = self._error
        if error is not None:
            raise RuntimeError(error)
        age = (time.monotonic_ns() - latest.monotonic_ns) / 1e9
        if age > max_age_seconds:
            raise RuntimeError(f"TMRTS feedback is stale ({age:.3f} s)")
        return latest

    def stop(self) -> bytes:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(1.0)
            if self._thread.is_alive():
                raise RuntimeError("TMRTS feedback receiver did not stop")
        return self._buffer


class GripperSnapshot(NamedTuple):
    state: str
    width_mm: float
    busy: bool
    last_action: str
    error: str | None


class RolloutGripper:
    """Single-owner Robotiq worker supporting explicit OPEN/CLOSE requests."""

    def __init__(self, modules: HardwareModules, client: Any, initial_status: Any) -> None:
        self.modules = modules
        self.client = client
        self._status = initial_status
        self._requested: str | None = None
        self._busy = False
        self._last_action = "NONE"
        self._error: str | None = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="rollout-gripper", daemon=False)
        self._thread.start()

    def request(self, action: str) -> bool:
        if action not in {"OPEN", "CLOSE"}:
            raise ValueError("gripper action must be OPEN or CLOSE")
        with self._lock:
            if self._error is not None:
                return False
            if self._requested == action or (self._busy and self._last_action == action):
                return True
            self._requested = action
            self._busy = True
            self._last_action = action
        self._wake.set()
        return True

    def request_open(self) -> bool:
        return self.request("OPEN")

    def request_stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def join(self, timeout: float) -> bool:
        if self._thread is None:
            return True
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def snapshot(self) -> GripperSnapshot:
        with self._lock:
            return GripperSnapshot(
                self.modules.xyz.state_text(self._status),
                float(self._status.width_mm),
                self._busy,
                self._last_action,
                self._error,
            )

    def wait_until_idle(self, timeout: float, keyboard: Any | None = None) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if keyboard is not None:
                keyboard.poll()
                if keyboard.stop_requested:
                    raise RuntimeError("operator requested stop while waiting for gripper")
            snapshot = self.snapshot()
            if snapshot.error is not None:
                raise RuntimeError(snapshot.error)
            if not snapshot.busy:
                return
            time.sleep(0.02)
        raise TimeoutError("timed out waiting for gripper")

    def _move(self, action: str) -> None:
        xyz = self.modules.xyz
        status = xyz.read_status(self.client)
        if status.fault or not status.activated or status.activation_status != 3:
            raise RuntimeError("Robotiq gripper is not activated and ready")
        width = GRIPPER_OPEN_WIDTH_MM if action == "OPEN" else GRIPPER_CLOSED_WIDTH_MM
        target_raw = xyz.width_mm_to_raw_position(width)
        speed_force = (GRIPPER_SPEED << 8) | GRIPPER_FORCE
        xyz.write_registers(self.client, [0x0900, target_raw, speed_force])
        deadline = time.monotonic() + GRIPPER_COMMAND_TIMEOUT_SECONDS
        while not self._stop.is_set() and time.monotonic() < deadline:
            status = xyz.read_status(self.client)
            with self._lock:
                self._status = status
            if status.fault:
                raise RuntimeError(f"Robotiq fault 0x{status.fault:02X}")
            if status.requested_raw == target_raw and not status.moving:
                return
            self._stop.wait(0.1)
        if not self._stop.is_set():
            raise TimeoutError(f"Robotiq {action.lower()} command timed out")

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                with self._lock:
                    requested = self._requested
                    self._requested = None
                if requested is not None:
                    self._move(requested)
                    with self._lock:
                        self._busy = False
                    continue
                status = self.modules.xyz.read_status(self.client)
                with self._lock:
                    self._status = status
                if status.fault:
                    raise RuntimeError(f"Robotiq fault 0x{status.fault:02X}")
                self._wake.wait(0.1)
                self._wake.clear()
        except Exception as exc:
            with self._lock:
                self._busy = False
                self._error = f"Robotiq worker failed: {exc}"
            self._stop.set()


class ObservationSource:
    def __init__(
        self,
        feedback: FeedbackReceiver,
        cameras: Any,
        gripper: RolloutGripper,
        prompt: str,
        action_space: str,
    ) -> None:
        self.feedback = feedback
        self.cameras = cameras
        self.gripper = gripper
        self.prompt = prompt
        self.action_space = action_space

    def capture(self) -> tuple[dict[str, Any], int]:
        feedback = self.feedback.snapshot()
        table, wrist = self.cameras.snapshots()
        now_ns = time.monotonic_ns()
        table_age = (now_ns - table.host_monotonic_ns) / 1e9
        wrist_age = (now_ns - wrist.host_monotonic_ns) / 1e9
        skew = abs(table.host_monotonic_ns - wrist.host_monotonic_ns) / 1e9
        if max(table_age, wrist_age) > MAX_CAMERA_AGE_SECONDS:
            raise RuntimeError(f"camera frame is stale (table={table_age:.3f}s, wrist={wrist_age:.3f}s)")
        if skew > MAX_CAMERA_SKEW_SECONDS:
            raise RuntimeError(f"camera skew is too large ({skew:.3f}s)")
        gripper = self.gripper.snapshot()
        if gripper.error is not None:
            raise RuntimeError(gripper.error)
        span = GRIPPER_OPEN_WIDTH_MM - GRIPPER_CLOSED_WIDTH_MM
        gripper_state = np.clip((GRIPPER_OPEN_WIDTH_MM - gripper.width_mm) / span, 0.0, 1.0)
        if self.action_space == "joint":
            # Training state: measured joint_1..joint_6 (rad) plus gripper.
            state = np.asarray(
                [*(math.radians(value) for value in feedback.state.joints), gripper_state],
                dtype=np.float32,
            )
        else:
            pose = feedback.state.base_pose
            state = np.asarray(
                [
                    *(value / 1000.0 for value in pose[:3]),
                    *(math.radians(value) for value in pose[3:]),
                    gripper_state,
                ],
                dtype=np.float32,
            )
        observation = {
            "observation/state": state,
            "observation/image": np.ascontiguousarray(table.image_bgr[:, :, ::-1]),
            "observation/wrist_image": np.ascontiguousarray(wrist.image_bgr[:, :, ::-1]),
            "prompt": self.prompt,
        }
        return observation, now_ns


class InferenceResult(NamedTuple):
    generation: int
    actions: np.ndarray | None
    observation_ns: int
    elapsed_seconds: float
    error: str | None


class UnusedPolicy:
    """Placeholder that keeps hold-only commissioning server-independent."""

    def infer(self, _: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("policy inference is disabled in --hold-only mode")


class InferenceWorker:
    """Run blocking WebSocket inference without blocking keyboard stop."""

    def __init__(self, policy: Any, source: ObservationSource) -> None:
        self.policy = policy
        self.source = source
        self._request: int | None = None
        self._result: InferenceResult | None = None
        self._busy_since: float | None = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="policy-inference", daemon=True)
        self._thread.start()

    def request(self, generation: int) -> bool:
        with self._lock:
            if self._request is not None or self._busy_since is not None:
                return False
            self._request = generation
        self._wake.set()
        return True

    def cancel(self) -> None:
        with self._lock:
            self._request = None
            self._result = None

    def busy_seconds(self) -> float | None:
        with self._lock:
            if self._busy_since is None:
                return None
            return time.monotonic() - self._busy_since

    def take_result(self) -> InferenceResult | None:
        with self._lock:
            result = self._result
            self._result = None
            return result

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait(0.1)
            self._wake.clear()
            with self._lock:
                generation = self._request
                self._request = None
                if generation is not None:
                    self._busy_since = time.monotonic()
            if generation is None:
                continue
            started = time.monotonic()
            observation_ns = time.monotonic_ns()
            try:
                observation, observation_ns = self.source.capture()
                output = self.policy.infer(observation)
                actions = np.asarray(output["actions"], dtype=np.float64)
                if actions.shape != (POLICY_HORIZON, 7) or not np.all(np.isfinite(actions)):
                    raise RuntimeError(f"policy returned invalid actions with shape {actions.shape}")
                result = InferenceResult(
                    generation,
                    actions,
                    observation_ns,
                    time.monotonic() - started,
                    None,
                )
            except Exception as exc:
                result = InferenceResult(
                    generation,
                    None,
                    observation_ns,
                    time.monotonic() - started,
                    f"policy inference failed: {exc}",
                )
            with self._lock:
                self._busy_since = None
                self._result = result


class RolloutKeyboard:
    """Focused Pygame controls compatible with guarded_joint_home()."""

    def __init__(
        self,
        pygame_module: Any,
        *,
        actuation_enabled: bool,
        table_serial: str,
        wrist_serial: str,
        prompt: str,
        task_prompts: Sequence[str],
        action_space: str,
    ) -> None:
        self.pygame = pygame_module
        self.actuation_enabled = actuation_enabled
        self.table_serial = table_serial
        self.wrist_serial = wrist_serial
        self.prompt = prompt
        self.task_prompts = tuple(task_prompts)
        self.action_space = action_space
        self.task_requested: int | None = None
        self.screen: Any | None = None
        self.title_font: Any | None = None
        self.font: Any | None = None
        self._latest_table: Any | None = None
        self._latest_wrist: Any | None = None
        self.start_requested = False
        self.x_requested = False
        self.home_requested = False
        self.stop_requested = False
        self.tag_requested: str | None = None
        self.focused = False
        self.pressed_keys: set[str] = set()
        self.orientation_enabled = False
        self._held: set[str] = set()
        self.home_motion_active = False
        self.home_abort_requested = False
        self.status = "STOPPED"
        self.detail = "S: start   X: software stop   H twice: home   Esc: exit"

    def __enter__(self) -> RolloutKeyboard:
        if self.pygame is None:
            raise RuntimeError("Pygame is required; install the tm7s-rollout dependency group")
        self.pygame.init()
        self.screen = self.pygame.display.set_mode((GUI_WIDTH, GUI_HEIGHT))
        self.pygame.display.set_caption("TM7S OpenPI Rollout")
        self.title_font = self.pygame.font.Font(None, 28)
        self.font = self.pygame.font.Font(None, 23)
        self.draw()
        return self

    def __exit__(self, *_: Any) -> None:
        self.pygame.quit()

    def set_status(self, status: str, detail: str) -> None:
        self.status = status
        self.detail = detail
        self.draw()

    def _camera_surface(self, frame: Any) -> Any:
        rgb = np.ascontiguousarray(frame.image_bgr[:, :, ::-1])
        height, width = rgb.shape[:2]
        surface = self.pygame.image.fromstring(rgb.tobytes(), (width, height), "RGB")
        return self.pygame.transform.smoothscale(
            surface,
            (GUI_PREVIEW_WIDTH, GUI_PREVIEW_HEIGHT),
        )

    def draw(self) -> None:
        if self.screen is None or self.font is None or self.title_font is None:
            return
        self.screen.fill((28, 31, 38))
        text_color = (235, 238, 245)
        placeholder = (53, 58, 68)
        labels = (
            (f"TABLE  {self.table_serial}", GUI_TABLE_X),
            (f"WRIST  {self.wrist_serial}", GUI_WRIST_X),
        )
        for label, x_position in labels:
            self.screen.blit(
                self.title_font.render(label, True, text_color),  # noqa: FBT003
                (x_position, 12),
            )

        for frame, x_position in (
            (self._latest_table, GUI_TABLE_X),
            (self._latest_wrist, GUI_WRIST_X),
        ):
            target = (
                x_position,
                GUI_PREVIEW_Y,
                GUI_PREVIEW_WIDTH,
                GUI_PREVIEW_HEIGHT,
            )
            if frame is None:
                self.pygame.draw.rect(self.screen, placeholder, target)
                waiting = self.title_font.render(
                    "Waiting for camera...",
                    True,  # noqa: FBT003
                    text_color,
                )
                waiting_rect = waiting.get_rect(
                    center=(
                        x_position + GUI_PREVIEW_WIDTH // 2,
                        GUI_PREVIEW_Y + GUI_PREVIEW_HEIGHT // 2,
                    )
                )
                self.screen.blit(waiting, waiting_rect)
            else:
                self.screen.blit(
                    self._camera_surface(frame),
                    (x_position, GUI_PREVIEW_Y),
                )

        mode = "LIVE ACTUATION" if self.actuation_enabled else "PREDICTION ONLY"
        lines = (
            f"TM7S POLICY ROLLOUT — {mode} — {self.action_space.upper()} SPACE — State: {self.status}",
            f"Task: {self.prompt}",
            self.detail,
            f"1-{len(self.task_prompts)}: task   S: start   X: stop   H twice: home   "
            "Up/Down: tag success/fail   Esc: exit",
            "Keep this window focused. X is not a safety-rated emergency stop.",
        )
        colors = (
            (255, 190, 80),
            (120, 200, 255),
            (220, 225, 232),
            (235, 238, 245),
            (255, 100, 100),
        )
        for index, (line, color) in enumerate(zip(lines, colors, strict=True)):
            self.screen.blit(
                self.font.render(line, True, color),  # noqa: FBT003
                (30, 510 + index * 43),
            )
        self.pygame.display.flip()

    def draw_preview(
        self,
        table: Any | None,
        wrist: Any | None,
        **__: Any,
    ) -> None:
        self._latest_table = table
        self._latest_wrist = wrist
        self.draw()

    def poll(self) -> None:
        for event in self.pygame.event.get():
            if event.type == self.pygame.QUIT:
                self.stop_requested = True
            elif event.type == self.pygame.KEYDOWN:
                key = self.pygame.key.name(event.key).lower()
                if key in self._held:
                    continue
                self._held.add(key)
                if key == "escape":
                    self.stop_requested = True
                elif key == "s":
                    self.start_requested = True
                elif key == "x":
                    self.x_requested = True
                    if self.home_motion_active:
                        # guarded_joint_home watches stop_requested. During a
                        # home trajectory, temporarily use that signal to make
                        # it stop TMRTC. home() clears it after recovering the
                        # stopped feedback/UI session.
                        self.home_abort_requested = True
                        self.stop_requested = True
                elif key == "h":
                    self.home_requested = True
                elif key == "up":
                    self.tag_requested = "success"
                elif key == "down":
                    self.tag_requested = "fail"
                elif key.strip("[]") in {str(n) for n in range(1, len(self.task_prompts) + 1)}:
                    # Top-row digits are named "1"; keypad digits are named "[1]".
                    self.task_requested = int(key.strip("[]"))
            elif event.type == self.pygame.KEYUP:
                self._held.discard(self.pygame.key.name(event.key).lower())
            elif event.type == self.pygame.WINDOWFOCUSLOST:
                self._held.clear()
        self.focused = bool(self.pygame.key.get_focused())

    def consume(self, name: str) -> bool:
        value = bool(getattr(self, name))
        setattr(self, name, False)
        return value


class RolloutRuntime:
    def __init__(
        self,
        modules: HardwareModules,
        keyboard: RolloutKeyboard,
        cameras: Any,
        gripper: RolloutGripper,
        tmrts_sock: socket.socket,
        feedback: FeedbackReceiver,
        tmrtc_sock: socket.socket | None,
        inference: InferenceWorker,
        safety: SafetyConfig,
        *,
        actuation_enabled: bool,
        hold_only: bool,
        inference_timeout_seconds: float,
        capture_dir: Path,
        action_space: str,
        task_prompts: Sequence[str],
        joint_safety: JointSafetyConfig | None = None,
        kinematics: JointKinematics | None = None,
        settle_before_inference: bool = False,
        overlap_steps: int = 0,
        run_log: JointRunLog | None = None,
        episode_log: EpisodeLog | None = None,
    ) -> None:
        if action_space == "joint" and (joint_safety is None or kinematics is None):
            raise ValueError("joint action space needs joint safety limits and kinematics")
        self.action_space = action_space
        self.task_prompts = tuple(task_prompts)
        self.joint_safety = joint_safety
        self.kinematics = kinematics
        self.command_period = 1.0 / (JOINT_COMMAND_RATE_HZ if action_space == "joint" else POLICY_RATE_HZ)
        self.next_policy_step = time.monotonic()
        self.settle_before_inference = settle_before_inference
        self.overlap_steps = overlap_steps
        self.run_log = run_log
        self.episode_log = episode_log
        self.steps_executed = 0
        self.request_step = 0
        self.chunk_start_time: float | None = None
        self.chunk_end_time: float | None = None
        self.inference_request_time: float | None = None
        # Joint mode streams S/J targets from a dedicated thread so GUI drawing
        # and inference cannot delay them. command_lock guards the filter,
        # streaming and every TMRTC send.
        self.command_lock = threading.Lock()
        self.streaming = False
        self.sender_error: str | None = None
        self._sender_stop = threading.Event()
        self._sender: threading.Thread | None = None
        self.capture_dir = capture_dir
        self.modules = modules
        self.keyboard = keyboard
        self.cameras = cameras
        self.gripper = gripper
        self.tmrts_sock = tmrts_sock
        self.feedback = feedback
        self.tmrtc_sock = tmrtc_sock
        self.inference = inference
        self.safety = safety
        self.actuation_enabled = actuation_enabled
        self.hold_only = hold_only
        self.inference_timeout_seconds = inference_timeout_seconds
        self.generation = 0
        self.running = False
        self.mode_active = False
        self.rtc_buffer = b""
        self.filter: CommandFilter | JointCommandFilter | None = None
        self.actions: deque[np.ndarray] = deque()
        self.next_tick = time.monotonic()
        self.inference_requested = False
        self.gripper_closed = gripper.snapshot().width_mm <= (GRIPPER_OPEN_WIDTH_MM + GRIPPER_CLOSED_WIDTH_MM) / 2.0
        self.home_armed_until = 0.0
        if action_space == "joint" and actuation_enabled and tmrtc_sock is not None:
            self._sender = threading.Thread(target=self._joint_sender_loop, name="tmrtc-joint-sender", daemon=True)
            self._sender.start()

    def _joint_sender_loop(self) -> None:
        """Send one S/J target every 20 ms while streaming is enabled."""
        period = 1.0 / JOINT_COMMAND_RATE_HZ
        next_send = time.monotonic()
        last_send: float | None = None
        last_warning = 0.0
        while not self._sender_stop.is_set():
            now = time.monotonic()
            if now < next_send:
                self._sender_stop.wait(next_send - now)
                continue
            gap = None
            try:
                with self.command_lock:
                    if self.streaming and isinstance(self.filter, JointCommandFilter) and self.tmrtc_sock is not None:
                        # Step by the real elapsed time so a late send cannot raise the speed.
                        dt = period if last_send is None else now - last_send
                        if self.filter.delta is not None:
                            self.filter.refresh_target(self.feedback.snapshot().state.joints, now)
                        live_delta = self.filter.delta
                        limited_before = self.filter.limited_steps
                        joints = self.filter.step(min(max(dt, 1e-3), 2.0 * period))
                        self.tmrtc_sock.sendall(self.modules.joint.build_tmrtc_joint_target(joints))
                        if self.run_log is not None:
                            self._log_send(now, live_delta, joints, limited=self.filter.limited_steps != limited_before)
                        gap = None if last_send is None else now - last_send
                        last_send = now
                    else:
                        last_send = None
            except Exception as exc:
                with self.command_lock:
                    self.streaming = False
                self.sender_error = f"joint target sender failed: {exc}"
                last_send = None
            if gap is not None and gap > JOINT_SEND_GAP_WARNING_SECONDS and now - last_warning >= 1.0:
                last_warning = now
                print(f"WARNING: {gap * 1000:.0f} ms gap between joint targets")
            next_send += period
            if next_send <= now:
                next_send = now + period

    def _log_send(self, now: float, delta: np.ndarray | None, command: Sequence[float], *, limited: bool) -> None:
        assert self.run_log is not None
        assert isinstance(self.filter, JointCommandFilter)
        latest = self.feedback.peek()
        age_ms = (time.monotonic_ns() - latest.monotonic_ns) / 1e6
        delta_text = ",".join(f"{v:.5f}" for v in delta) if delta is not None else ",,,,,"
        self.run_log.sends.write(
            f"{now:.6f},{self.generation},{self.steps_executed},{int(delta is not None)},{int(limited)},"
            f"{age_ms:.1f},"
            + ",".join(f"{v:.5f}" for v in (*latest.state.joints, *self.filter.target, *command))
            + f",{delta_text}\n"
        )

    def close(self) -> None:
        if self.episode_log is not None:
            self.episode_log.flush_untagged()
        self._sender_stop.set()
        if self._sender is not None:
            self._sender.join(1.0)

    def _build_mode_setting(self, transaction_id: bytes) -> bytes:
        """Mode 8 settings: Position/Cartesian (SC) or Position/Joint (SJ)."""
        if self.action_space == "joint":
            settings = b"SJ" + struct.pack("<ifi", ACCELERATION_TIME_MS, GAIN, JOINT_CONTROL_INTERVAL_MS)
        else:
            settings = b"SC" + struct.pack("<ifi", ACCELERATION_TIME_MS, GAIN, CONTROL_INTERVAL_MS)
        return self.modules.xyz.build_tmrtc_packet(transaction_id + b",8," + settings)

    def _new_feedback(self, state: Any) -> None:
        self.feedback = FeedbackReceiver(
            self.tmrts_sock,
            self.modules,
            state,
            self.safety,
            self.kinematics,
            self.run_log,
            self.feedback.extra_items,
        )
        self.feedback.start()
        self.inference.source.feedback = self.feedback

    def _new_filter(self, state: Any) -> CommandFilter | JointCommandFilter:
        if self.action_space == "joint":
            assert self.joint_safety is not None
            assert self.kinematics is not None
            return JointCommandFilter(state.joints, self.safety, self.joint_safety, self.kinematics)
        return CommandFilter(state.base_pose, self.safety)

    def _capture_stable(self) -> Any:
        self.feedback.stop()
        state = self.modules.hold.capture_stable_state(self.tmrts_sock)
        self._new_feedback(state)
        return state

    def _start_live_hold(self) -> None:
        if not self.actuation_enabled or self.tmrtc_sock is None:
            return
        state = self._capture_stable()
        self.safety.validate_target(state.base_pose, measured=True)
        set_id = b"SETPOL"
        start_id = b"STARTPOL"
        self.tmrtc_sock.settimeout(3.0)
        self.tmrtc_sock.sendall(self._build_mode_setting(set_id))
        self.rtc_buffer = self.modules.xyz.wait_for_tmrtc_ack(self.tmrtc_sock, set_id, self.rtc_buffer)
        self.tmrtc_sock.sendall(self.modules.xyz.build_tmrtc_start(start_id))
        self.rtc_buffer = self.modules.xyz.wait_for_tmrtc_ack(self.tmrtc_sock, start_id, self.rtc_buffer)
        self.tmrtc_sock.settimeout(0.25)
        self.sender_error = None
        with self.command_lock:
            self.filter = self._new_filter(state)
            self.mode_active = True
            self.streaming = self.action_space == "joint"
        self.next_tick = time.monotonic()

    def _save_start_frames(self) -> str:
        """Save the table and wrist frames seen when S is pressed; return their path prefix."""
        try:
            table, wrist = self.cameras.snapshots()
            stamp = time.strftime("%Y%m%d_%H%M%S")
            self.capture_dir.mkdir(parents=True, exist_ok=True)
            for name, frame in (("table", table), ("wrist", wrist)):
                path = self.capture_dir / f"{stamp}_{name}.png"
                Image.fromarray(np.ascontiguousarray(frame.image_bgr[:, :, ::-1])).save(path)
            print(f"Saved start frames to {self.capture_dir.resolve()}/{stamp}_*.png")
            return str(self.capture_dir / f"{stamp}_*.png")
        except Exception as exc:
            # A failed snapshot save must never block or fault the rollout.
            print(f"WARNING: could not save start frames: {exc}", file=sys.stderr)
            return ""

    def start(self) -> None:
        if self.running:
            return
        start_frames = self._save_start_frames()
        self.generation += 1
        self.actions.clear()
        self.chunk_start_time = self.chunk_end_time = self.inference_request_time = None
        self.inference.cancel()
        if self.actuation_enabled:
            self._start_live_hold()
        elif self.action_space == "joint":
            # Prediction-only still runs every joint target through the guards.
            self.filter = self._new_filter(self.feedback.snapshot().state)
        self.running = True
        self.inference_requested = False
        if self.episode_log is not None and not self.hold_only:
            self.episode_log.begin(
                generation=self.generation,
                prompt=self.inference.source.prompt,
                steps=self.steps_executed,
                start_frames=start_frames,
            )
        detail = "holding measured pose; X tests Mode-7 stop" if self.hold_only else "waiting for fresh inference"
        self.keyboard.set_status("RUNNING", detail)

    def select_task(self, number: int) -> None:
        if self.running:
            print("Task change ignored while running; press X first.")
            return
        prompt = self.task_prompts[number - 1]
        self.inference.source.prompt = prompt
        self.keyboard.prompt = prompt
        self.keyboard.set_status("STOPPED", f"task {number} selected; press S to start")
        print(f"Task {number}: {prompt}")

    def software_stop(self, reason: str) -> None:
        if self.running and self.episode_log is not None:
            self.episode_log.end(reason, self.steps_executed)
        self.generation += 1
        self.running = False
        self.actions.clear()
        self.inference.cancel()
        self.inference_requested = False
        with self.command_lock:
            # Stop the joint sender before Mode-7 stop so no target follows it.
            self.streaming = False
            if self.filter is not None:
                self.filter.hold()
        if self.mode_active and self.tmrtc_sock is not None:
            stop_id = b"STOPPOL"
            try:
                self.tmrtc_sock.settimeout(TMRTC_ACK_TIMEOUT_SECONDS)
                self.tmrtc_sock.sendall(self.modules.xyz.build_tmrtc_stop(stop_id))
                self.rtc_buffer = self.modules.xyz.wait_for_tmrtc_ack(
                    self.tmrtc_sock,
                    stop_id,
                    self.rtc_buffer,
                    timeout=TMRTC_ACK_TIMEOUT_SECONDS,
                )
            finally:
                self.mode_active = False
                self.filter = None
        elif not self.actuation_enabled:
            self.filter = None
        self.keyboard.set_status("STOPPED", reason + "; press S for a fresh start")
        print(f"SOFTWARE STOP: {reason}")

    def _request_inference_if_needed(self) -> None:
        if self.hold_only or not self.running or self.inference_requested:
            return
        joint_filter = isinstance(self.filter, JointCommandFilter)
        if self.overlap_steps > 0 and joint_filter:
            # Overlap: request the next chunk while the current one still runs.
            if len(self.actions) > self.overlap_steps:
                return
            if self.inference.request(self.generation):
                self.inference_requested = True
                self.inference_request_time = time.monotonic()
                self.request_step = self.steps_executed
            return
        if self.actions:
            return
        # Joint mode infers right after the chunk, as in teleop: it waits for
        # neither the arm nor the gripper. The demos were rarely at rest, and in
        # 74% of the 1125 samples with the gripper moving the arm moved too
        # (waiting for the gripper paused the arm 1.2-1.6 s, user 2026-11-26).
        # TCP mode and --settle-before-inference still wait for both.
        if self.actuation_enabled and self.filter is not None and (self.settle_before_inference or not joint_filter):
            with self.command_lock:
                stationary = self.filter.stationary
                command_joints = self.filter.joints if isinstance(self.filter, JointCommandFilter) else None
            if not stationary or self.gripper.snapshot().busy:
                return
            actual = self.feedback.snapshot().state
            if command_joints is not None:
                joint_error = max(abs(a - c) for a, c in zip(actual.joints, command_joints, strict=True))
                if joint_error > JOINT_INFERENCE_SETTLED_DEG:
                    return
            else:
                position_error, orientation_error = self.modules.hold.pose_error(actual.base_pose, self.filter.pose)
                if (
                    position_error > INFERENCE_SETTLED_POSITION_MM
                    or orientation_error > INFERENCE_SETTLED_ORIENTATION_DEG
                ):
                    return
        if self.inference.request(self.generation):
            self.inference_requested = True
            self.inference_request_time = time.monotonic()
            self.keyboard.set_status("INFER", "policy predicting the next chunk")

    def _process_inference(self) -> None:
        busy = self.inference.busy_seconds()
        if self.running and self.inference_requested and busy is not None and busy > self.inference_timeout_seconds:
            self.software_stop(f"inference exceeded {self.inference_timeout_seconds:.1f}s timeout")
            return
        result = self.inference.take_result()
        if result is None:
            return
        self.inference_requested = False
        if result.generation != self.generation or not self.running:
            print("Discarded inference result from an invalidated generation.")
            return
        if result.error is not None or result.actions is None:
            self.software_stop(result.error or "inference returned no actions")
            return
        age = (time.monotonic_ns() - result.observation_ns) / 1e9
        if age > self.inference_timeout_seconds:
            self.software_stop(f"inference result is stale ({age:.3f}s)")
            return
        if self.action_space == "joint":
            self._report_joint_chunk(result.actions)
        if self.overlap_steps > 0 and self.action_space == "joint":
            self._splice_overlapped_chunk(result)
            return
        if self.action_space == "joint":
            self._report_cycle_timing(result.elapsed_seconds)
        self.actions.extend(result.actions)
        self.next_policy_step = time.monotonic()
        self.chunk_start_time = self.next_policy_step
        self.keyboard.set_status(
            "EXECUTE" if self.actuation_enabled else "SIMULATE",
            f"16-action chunk; inference {result.elapsed_seconds:.3f}s",
        )

    def _splice_overlapped_chunk(self, result: InferenceResult) -> None:
        """Replace the rest of the running chunk with the new one, minus stale steps.

        Action i of the new chunk belongs to the i-th step after its
        observation. The steps executed since the request already used that
        time, so they are skipped.
        """
        assert result.actions is not None
        now = time.monotonic()
        skip = self.steps_executed - self.request_step
        if skip >= POLICY_HORIZON:
            print(f"Discarded a chunk that is {skip} steps stale; requesting a fresh one.")
            return
        paused = not self.actions
        pause = now - self.chunk_end_time if paused and self.chunk_end_time is not None else 0.0
        self.actions.clear()
        self.actions.extend(result.actions[skip:])
        if paused:
            # The previous chunk ran out before this one arrived: start at once.
            self.next_policy_step = now
        self.chunk_end_time = None
        print(
            f"Cycle: inference {result.elapsed_seconds:.2f}s, skipped {skip} stale steps, "
            + (f"arm waited {pause:.2f}s" if paused else "no pause")
        )
        self.keyboard.set_status(
            "EXECUTE" if self.actuation_enabled else "SIMULATE",
            f"overlapped chunk; inference {result.elapsed_seconds:.3f}s; skipped {skip}",
        )

    def _apply_gripper(self, value: float) -> None:
        if value >= GRIPPER_CLOSE_THRESHOLD and not self.gripper_closed:
            if not self.gripper.request("CLOSE"):
                raise RuntimeError("gripper rejected CLOSE request")
            self.gripper_closed = True
        elif value <= GRIPPER_OPEN_THRESHOLD and self.gripper_closed:
            if not self.gripper.request("OPEN"):
                raise RuntimeError("gripper rejected OPEN request")
            self.gripper_closed = False

    def _report_joint_chunk(self, actions: np.ndarray) -> None:
        """Print a per-chunk summary to compare with the training data."""
        deltas = np.rad2deg(actions[:, :6])
        peak = np.max(np.abs(deltas), axis=0)
        print(
            "Chunk max |delta| deg: "
            + np.array2string(peak, precision=2)
            + f"; gripper {actions[:, 6].min():.2f}..{actions[:, 6].max():.2f}"
        )
        with self.command_lock:
            if isinstance(self.filter, JointCommandFilter) and self.filter.limited_steps:
                print(f"Arm-point speed limit slowed {self.filter.limited_steps} sends since the last chunk")
                self.filter.limited_steps = 0
        joints = np.asarray(self.feedback.snapshot().state.joints)
        low = np.asarray(JOINT_DATASET_STATE_Q01_DEG) - JOINT_DATASET_RANGE_WARNING_DEG
        high = np.asarray(JOINT_DATASET_STATE_Q99_DEG) + JOINT_DATASET_RANGE_WARNING_DEG
        outside = [f"J{i + 1}={joints[i]:.1f}" for i in range(6) if not low[i] <= joints[i] <= high[i]]
        if outside:
            print("WARNING: joints outside the training q01-q99 range (deg): " + ", ".join(outside))

    def _report_cycle_timing(self, inference_seconds: float) -> None:
        """Print how long the last chunk ran and how long the gap to this chunk was."""
        now = time.monotonic()
        if self.chunk_start_time is not None and self.chunk_end_time is not None:
            execute = self.chunk_end_time - self.chunk_start_time
            wait = (self.inference_request_time or self.chunk_end_time) - self.chunk_end_time
            print(
                f"Cycle: chunk {execute:.2f}s, wait before inference {max(wait, 0.0):.2f}s, "
                f"inference {inference_seconds:.2f}s, total gap {now - self.chunk_end_time:.2f}s"
            )
        self.chunk_end_time = None

    def _tick_joint(self) -> None:
        if not isinstance(self.filter, JointCommandFilter):
            raise RuntimeError("joint rollout has no joint command filter")
        now = time.monotonic()
        if self.actions and now >= self.next_policy_step:
            action = self.actions.popleft()
            # The delta is relative to the joints measured at this step; the
            # sender keeps re-applying it to fresh feedback until the step ends.
            measured = self.feedback.snapshot().state.joints
            with self.command_lock:
                _, _, gripper_value = self.filter.set_target_from_action(
                    action, measured, until=now + 1.0 / POLICY_RATE_HZ + JOINT_STEP_EXPIRY_GRACE_SECONDS
                )
            if self.mode_active:
                self._apply_gripper(gripper_value)
            self.steps_executed += 1
            self.next_policy_step += 1.0 / POLICY_RATE_HZ
            if self.next_policy_step <= now:
                self.next_policy_step = now + 1.0 / POLICY_RATE_HZ
            if not self.actions:
                self.chunk_end_time = now
        if not self.hold_only and (self.overlap_steps > 0 or not self.actions):
            self._request_inference_if_needed()

    def _tick(self) -> None:
        if not self.running:
            return
        if self.action_space == "joint":
            self._tick_joint()
            return
        if self.actuation_enabled and self.mode_active:
            if self.filter is None or self.tmrtc_sock is None:
                raise RuntimeError("live mode has no command filter or TMRTC socket")
            if self.actions:
                pose, gripper_value = self.filter.step(self.actions.popleft(), 1.0 / POLICY_RATE_HZ)
                self._apply_gripper(gripper_value)
            else:
                pose = self.filter.decelerate(1.0 / POLICY_RATE_HZ)
            self.tmrtc_sock.sendall(self.modules.xyz.build_tmrtc_pose_target(pose))
        elif self.actions:
            self.actions.popleft()

        if not self.actions and not self.hold_only:
            self._request_inference_if_needed()

    def home(self) -> None:
        now = time.monotonic()
        if not self.actuation_enabled or self.tmrtc_sock is None:
            self.home_armed_until = 0.0
            print("HOME ignored in prediction-only mode.")
            return
        if now > self.home_armed_until:
            self.home_armed_until = now + HOME_CONFIRMATION_SECONDS
            self.keyboard.set_status(
                "HOME ARMED",
                f"press H again within {HOME_CONFIRMATION_SECONDS:.0f}s",
            )
            return

        self.home_armed_until = 0.0
        self.keyboard.home_motion_active = True
        session = None
        feedback_stopped = False
        try:
            self.software_stop("home requested")
            self.gripper.request_open()
            self.keyboard.set_status("HOME", "opening gripper before guarded joint home")
            self.gripper.wait_until_idle(GRIPPER_COMMAND_TIMEOUT_SECONDS, self.keyboard)
            self.gripper_closed = False

            self.feedback.stop()
            feedback_stopped = True
            session = self.modules.collection.MotionSession(
                stream=None,
                rtc_buffer=self.rtc_buffer,
                mode_active=False,
                mode_name="none",
            )
            current_state = self.modules.hold.capture_stable_state(self.tmrts_sock)
            settled, _ = self.modules.collection.guarded_joint_home(
                self.tmrts_sock,
                self.tmrtc_sock,
                self.keyboard,
                session,
                current_state,
                b"",
                self.gripper,
                self.cameras,
                self.modules.xyz.MAX_ORIENTATION_FROM_START_DEG,
            )
            self.modules.collection.stop_active_mode(self.tmrtc_sock, session, b"STOPHOLD")
            self.rtc_buffer = session.rtc_buffer
            self._new_feedback(settled)
            self.keyboard.set_status("STOPPED", "home reached; gripper open; press S to start")
        except Exception:
            if not self.keyboard.home_abort_requested:
                raise
            if session is not None:
                if session.mode_active:
                    self.modules.collection.stop_active_mode(
                        self.tmrtc_sock,
                        session,
                        b"STOPHOMEX",
                    )
                self.rtc_buffer = session.rtc_buffer
            if feedback_stopped:
                settled = self.modules.hold.capture_stable_state(self.tmrts_sock)
                self._new_feedback(settled)
            self.keyboard.x_requested = False
            self.keyboard.stop_requested = False
            self.keyboard.home_abort_requested = False
            self.keyboard.set_status(
                "STOPPED",
                "home aborted by X; press S for a fresh start",
            )
            print("SOFTWARE STOP: X aborted guarded home; rollout remains open")
        finally:
            self.keyboard.home_motion_active = False

    def _check_tracking(self) -> None:
        actual = self.feedback.snapshot().state
        if isinstance(self.filter, JointCommandFilter):
            with self.command_lock:
                command_joints = self.filter.joints
            errors = [abs(a - c) for a, c in zip(actual.joints, command_joints, strict=True)]
            worst = int(np.argmax(errors))
            if errors[worst] > JOINT_TRACKING_ABORT_DEG:
                raise RuntimeError(
                    f"J{worst + 1} tracking error exceeded {JOINT_TRACKING_ABORT_DEG:.1f} deg ({errors[worst]:.3f} deg)"
                )
            return
        assert self.filter is not None
        position_error, orientation_error = self.modules.hold.pose_error(actual.base_pose, self.filter.pose)
        if position_error >= self.modules.xyz.TRACKING_ABORT_MM:
            raise RuntimeError(
                "Cartesian tracking error exceeded "
                f"{self.modules.xyz.TRACKING_ABORT_MM:.1f} mm "
                f"({position_error:.3f} mm)"
            )
        if orientation_error > self.modules.xyz.MAX_TRACKING_ORIENTATION_ERROR_DEG:
            raise RuntimeError(
                "orientation tracking error exceeded "
                f"{self.modules.xyz.MAX_TRACKING_ORIENTATION_ERROR_DEG:.1f} deg "
                f"({orientation_error:.3f} deg)"
            )

    def run(self) -> None:
        period = self.command_period
        preview_period = 1.0 / GUI_PREVIEW_RATE_HZ
        next_preview = time.monotonic()
        while not self.keyboard.stop_requested:
            self.keyboard.poll()
            if self.keyboard.consume("x_requested"):
                self.software_stop("X pressed")
            if self.keyboard.consume("home_requested"):
                self.home()
            if self.keyboard.task_requested is not None:
                self.select_task(self.keyboard.task_requested)
                self.keyboard.task_requested = None
            if self.keyboard.consume("start_requested"):
                self.start()
            if self.keyboard.tag_requested is not None:
                outcome, self.keyboard.tag_requested = self.keyboard.tag_requested, None
                if self.episode_log is None or not self.episode_log.tag(outcome):
                    print("Tag ignored: no stopped, untagged episode (press X to end the episode first).")

            try:
                if self.sender_error is not None:
                    error, self.sender_error = self.sender_error, None
                    raise RuntimeError(error)
                self.feedback.snapshot()
                gripper = self.gripper.snapshot()
                if gripper.error is not None:
                    raise RuntimeError(gripper.error)
                self.cameras.raise_if_failed()
                now = time.monotonic()
                if now >= next_preview:
                    table, wrist = self.cameras.snapshots()
                    self.keyboard.draw_preview(table, wrist)
                    next_preview += preview_period
                    if next_preview <= now:
                        next_preview = now + preview_period
                self._process_inference()
                if self.mode_active and self.filter is not None:
                    self._check_tracking()
                now = time.monotonic()
                if now >= self.next_tick:
                    self._tick()
                    self.next_tick += period
                    if self.next_tick <= now:
                        self.next_tick = now + period
            except Exception as exc:
                try:
                    self.software_stop(str(exc))
                except Exception as stop_exc:
                    self.keyboard.set_status("FAULT", f"{exc}; stop failed: {stop_exc}")
                    raise RuntimeError(f"rollout fault: {exc}; software stop failed: {stop_exc}") from exc
            time.sleep(0.005)


def warm_up_policy(policy: Any, source: ObservationSource, keyboard: RolloutKeyboard, timeout: float) -> None:
    """Run one inference before the operator can press S.

    The server JIT-compiles the model on its first request, which can take far
    longer than the rollout's inference timeout. No robot command is sent.
    """
    keyboard.set_status("WARM-UP", "first inference compiles the model; the robot is not commanded")
    print("Warming up the policy (the first inference compiles the model; this can take a few minutes)...")
    result: dict[str, Any] = {}

    def work() -> None:
        try:
            observation, _ = source.capture()
            started = time.monotonic()
            actions = np.asarray(policy.infer(observation)["actions"])
            result["elapsed"] = time.monotonic() - started
            result["shape"] = actions.shape
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=work, name="policy-warm-up", daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while thread.is_alive():
        keyboard.pygame.event.pump()  # keep the window responsive
        if time.monotonic() > deadline:
            raise TimeoutError(f"policy warm-up exceeded {timeout:.0f}s")
        time.sleep(0.05)
    if "error" in result:
        raise RuntimeError(f"policy warm-up failed: {result['error']}")
    if result["shape"] != (POLICY_HORIZON, 7):
        raise RuntimeError(f"policy returned actions with shape {result['shape']}, expected ({POLICY_HORIZON}, 7)")
    print(f"Policy warm-up done in {result['elapsed']:.1f}s.")
    keyboard.set_status("STOPPED", "S: start   X: software stop   H twice: home   Esc: exit")


def initialize_gripper(modules: HardwareModules, *, allow_activation: bool) -> tuple[Any, RolloutGripper]:
    xyz = modules.xyz
    client = xyz.create_client(xyz.GRIPPER_SERIAL_PORT)
    if not client.connect():
        raise ConnectionError("Robotiq connection failed")
    status = xyz.read_status(client)
    if status.fault and status.fault != 0x09:
        raise RuntimeError(f"Robotiq fault 0x{status.fault:02X}")
    if status.fault == 0x09 and status.activated:
        status = xyz.wait_for_gripper_watchdog_clear(client, status)
    if not status.activated or status.activation_status == 0:
        if not allow_activation:
            raise RuntimeError(
                "Robotiq is not activated; prediction-only mode will not run the movement-producing activation cycle"
            )
        input("The gripper may move during activation. Clear its workspace, then press Enter: ")
        if not xyz.reset_and_activate(client):
            raise RuntimeError("Robotiq activation failed")
        status = xyz.read_status(client)
    if status.fault or not status.activated or status.activation_status != 3:
        raise RuntimeError("Robotiq gripper is not ready")
    controller = RolloutGripper(modules, client, status)
    controller.start()
    return client, controller


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--teleop-root", type=Path, default=DEFAULT_TELEOP_ROOT)
    parser.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP)
    parser.add_argument("--policy-host", default="localhost")
    parser.add_argument("--policy-port", type=int, default=8000)
    parser.add_argument("--table-camera", default=DEFAULT_TABLE_CAMERA)
    parser.add_argument("--wrist-camera", default=DEFAULT_WRIST_CAMERA)
    parser.add_argument(
        "--camera-exposure",
        choices=("auto", "sim"),
        default="sim",
        help="sim (default since 2026-11-27): fixed exposure 333 (x100 us), gain 40, auto white balance, "
        "60 Hz, from ~/tm_robot_sim_rei; auto: camera defaults, as in the training data",
    )
    parser.add_argument(
        "--action-space",
        choices=("joint", "tcp"),
        default="joint",
        help="joint: pi05_tm7s_joint_delta_lora (joint deltas); tcp: archived absolute-TCP models",
    )
    parser.add_argument("--prompt", default=None, help="starting task (default: task 1 of the action space)")
    parser.add_argument(
        "--capture-dir",
        type=Path,
        default=DEFAULT_CAPTURE_DIR,
        help="folder for the table/wrist frames saved each time S is pressed",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=DEFAULT_LOG_DIR,
        help="folder for the joint-mode CSV logs (TMRTS readings and 50 Hz sends)",
    )
    parser.add_argument("--enable-actuation", action="store_true")
    parser.add_argument(
        "--hold-only",
        action="store_true",
        help="commission X/Mode-7 stop while streaming only the measured hold pose",
    )
    parser.add_argument("--enable-policy-orientation", action="store_true")
    parser.add_argument("--max-linear-speed-mm-s", type=float, default=DEFAULT_MAX_LINEAR_SPEED_MM_S)
    parser.add_argument("--max-linear-accel-mm-s2", type=float, default=DEFAULT_MAX_LINEAR_ACCEL_MM_S2)
    parser.add_argument("--max-angular-speed-deg-s", type=float, default=DEFAULT_MAX_ANGULAR_SPEED_DEG_S)
    parser.add_argument("--max-angular-accel-deg-s2", type=float, default=DEFAULT_MAX_ANGULAR_ACCEL_DEG_S2)
    parser.add_argument("--inference-timeout-seconds", type=float, default=DEFAULT_INFERENCE_TIMEOUT_SECONDS)
    joint = parser.add_argument_group("joint action space")
    joint.add_argument("--max-joint-speed-deg-s", type=float, default=DEFAULT_MAX_JOINT_SPEED_DEG_S)
    joint.add_argument("--max-joint-accel-deg-s2", type=float, default=DEFAULT_MAX_JOINT_ACCEL_DEG_S2)
    joint.add_argument(
        "--max-arm-point-speed-mm-s",
        type=float,
        default=DEFAULT_MAX_ARM_POINT_SPEED_MM_S,
        help="slow each step so the elbow, wrist, flange and gripper tip stay below this "
        f"(must be below TMflow's {TMFLOW_REDUCED_SPEED_LIMIT_MM_S:.0f} mm/s reduced-speed stop)",
    )
    joint.add_argument(
        "--max-policy-delta-deg",
        type=float,
        default=DEFAULT_MAX_POLICY_DELTA_DEG,
        help="software stop if any predicted joint delta is larger",
    )
    joint.add_argument(
        "--overlap-steps",
        type=int,
        default=None,
        help="overlap inference with execution: request the next chunk when this many steps "
        f"of the current chunk remain, then skip its stale steps (0 = off; joint default "
        f"{DEFAULT_JOINT_OVERLAP_STEPS}, TCP mode does not support it)",
    )
    joint.add_argument(
        "--no-tmrts-torque",
        action="store_true",
        help="do not request Joint_Torque/TCP_Force from TMRTS (if the controller rejects them)",
    )
    joint.add_argument(
        "--settle-before-inference",
        action="store_true",
        help="old behaviour: wait until the command has landed and every joint is within "
        f"{JOINT_INFERENCE_SETTLED_DEG} deg before inferring the next chunk",
    )
    joint.add_argument(
        "--max-joint-travel-deg",
        type=float,
        default=DEFAULT_MAX_JOINT_TRAVEL_DEG,
        help="per-joint travel allowed from the joints measured at S",
    )
    return parser


def run_self_test(modules: HardwareModules) -> None:
    safety = SafetyConfig(
        tuple(modules.xyz.WORKSPACE_MIN_ROBOTBASE_MM),
        rollout_workspace_max(modules),
        DEFAULT_MAX_LINEAR_SPEED_MM_S,
        DEFAULT_MAX_LINEAR_ACCEL_MM_S2,
        DEFAULT_MAX_ANGULAR_SPEED_DEG_S,
        DEFAULT_MAX_ANGULAR_ACCEL_DEG_S2,
    )
    # Inside the RobotBase workspace of the rotated base.
    start = np.asarray([400.0, 0.0, 350.0, 179.0, 0.0, 0.0])
    limiter = CommandFilter(start, safety)
    target = np.asarray([0.5, 0.0, 0.35, 0.0, 0.0, 0.0, 0.0])
    previous = np.asarray(limiter.pose[:3])
    previous_velocity = np.zeros(3)
    dt = 1.0 / POLICY_RATE_HZ
    for _ in range(100):
        pose, _ = limiter.step(target, dt)
        current = np.asarray(pose[:3])
        velocity = (current - previous) / dt
        assert np.linalg.norm(velocity) <= DEFAULT_MAX_LINEAR_SPEED_MM_S + 1e-6
        assert np.linalg.norm(velocity - previous_velocity) <= DEFAULT_MAX_LINEAR_ACCEL_MM_S2 * dt + 1e-6
        assert np.allclose(pose[3:], start[3:])
        previous = current
        previous_velocity = velocity
    reverse_target = np.asarray([0.3, 0.0, 0.35, 0.0, 0.0, 0.0, 0.0])
    for _ in range(20):
        pose, _ = limiter.step(reverse_target, dt)
        current = np.asarray(pose[:3])
        velocity = (current - previous) / dt
        assert np.linalg.norm(velocity) <= DEFAULT_MAX_LINEAR_SPEED_MM_S + 1e-6
        assert np.linalg.norm(velocity - previous_velocity) <= DEFAULT_MAX_LINEAR_ACCEL_MM_S2 * dt + 1e-6
        previous = current
        previous_velocity = velocity
    for _ in range(20):
        pose = limiter.decelerate(dt)
        current = np.asarray(pose[:3])
        velocity = (current - previous) / dt
        assert np.linalg.norm(velocity) <= DEFAULT_MAX_LINEAR_SPEED_MM_S + 1e-6
        assert np.linalg.norm(velocity - previous_velocity) <= DEFAULT_MAX_LINEAR_ACCEL_MM_S2 * dt + 1e-6
        previous = current
        previous_velocity = velocity
        if limiter.stationary:
            break
    assert limiter.stationary
    try:
        safety.validate_target((-1000.0, 450.0, 350.0, 179.0, 0.0, 0.0))
    except RuntimeError:
        pass
    else:
        raise AssertionError("workspace guard did not reject an outside target")
    ceiling = safety.workspace_max_mm[2]
    near_miss, changed = safety.clip_near_miss((400.0, 0.0, ceiling + 1.1, 179.0, 0.0, 0.0))
    assert changed
    assert near_miss[2] == ceiling
    far_miss, changed = safety.clip_near_miss((400.0, 0.0, ceiling + NEAR_MISS_CLIP_MM + 1.0, 179.0, 0.0, 0.0))
    assert not changed
    try:
        safety.validate_target(far_miss)
    except RuntimeError:
        pass
    else:
        raise AssertionError("workspace guard did not reject a far-outside target")
    run_joint_self_test(modules)
    print("TM7S rollout self-test passed.")


def _expect_runtime_error(function: Any, message: str) -> None:
    try:
        function()
    except RuntimeError:
        return
    raise AssertionError(message)


def run_joint_self_test(modules: HardwareModules) -> None:
    home = modules.collection.HOME_JOINTS_DEG
    # Measured TMRTS TCP at this home pose (moxi AGENT_HANDOFF.md).
    measured_home_tcp = (398.4, 147.7, 391.8, -180.0, -0.2, -89.8)
    raw_fk = flange_transform(home)[:3, 3]
    assert np.linalg.norm(raw_fk - np.asarray(measured_home_tcp[:3])) < 5.0, raw_fk
    kinematics = JointKinematics.calibrate(home, measured_home_tcp)
    assert kinematics.check_measured(home, measured_home_tcp) < 1e-6
    _expect_runtime_error(
        lambda: kinematics.check_measured(home, (398.4 + 20.0, 147.7, 391.8, 0.0, 0.0, 0.0)),
        "FK residual guard did not trigger",
    )

    dt = 1.0 / JOINT_COMMAND_RATE_HZ
    limiter = JointRateLimiter(home, DEFAULT_MAX_JOINT_SPEED_DEG_S, DEFAULT_MAX_JOINT_ACCEL_DEG_S2)
    goal = np.asarray(home) + np.asarray([30.0, -10.0, 5.0, 0.0, 0.5, 0.0])
    previous = limiter.value.copy()
    previous_velocity = np.zeros(6)
    for _ in range(500):
        current = limiter.step(goal, dt)
        velocity = (current - previous) / dt
        assert np.all(np.abs(velocity) <= DEFAULT_MAX_JOINT_SPEED_DEG_S + 1e-6)
        # Landing snaps the last <1e-4 deg, so allow that on top of the accel bound.
        assert np.all(np.abs(velocity - previous_velocity) <= DEFAULT_MAX_JOINT_ACCEL_DEG_S2 * dt + 1e-2 / dt)
        previous, previous_velocity = current, velocity
        if limiter.stationary and np.array_equal(current, goal):
            break
    assert limiter.stationary
    assert np.array_equal(limiter.value, goal)

    joint_safety = JointSafetyConfig(
        DEFAULT_MAX_JOINT_SPEED_DEG_S,
        DEFAULT_MAX_JOINT_ACCEL_DEG_S2,
        DEFAULT_MAX_POLICY_DELTA_DEG,
        DEFAULT_MAX_JOINT_TRAVEL_DEG,
        DEFAULT_MAX_ARM_POINT_SPEED_MM_S,
    )
    safety = SafetyConfig(
        JOINT_WORKSPACE_MIN_ROBOTBASE_MM,
        JOINT_WORKSPACE_MAX_ROBOTBASE_MM,
        DEFAULT_MAX_LINEAR_SPEED_MM_S,
        DEFAULT_MAX_LINEAR_ACCEL_MM_S2,
        DEFAULT_MAX_ANGULAR_SPEED_DEG_S,
        DEFAULT_MAX_ANGULAR_ACCEL_DEG_S2,
    )
    joint_filter = JointCommandFilter(home, safety, joint_safety, kinematics)
    small = np.asarray([*np.radians([1.0, -0.5, 0.5, 0.0, 0.2, -0.3]), 1.0])
    target, tcp, gripper_value = joint_filter.set_target_from_action(small, home)
    assert np.allclose(target, np.asarray(home) + np.rad2deg(small[:6]))
    assert gripper_value == 1.0
    assert np.all(np.isfinite(tcp))
    # The step (until=0) has already expired: the arm, at rest, stays where it is.
    joint_filter.refresh_target(home, now=1.0)
    for _ in range(50):
        command = joint_filter.step(dt)
    assert np.allclose(command, home)
    assert joint_filter.stationary
    # Arm-point limit: five joints moving together at the joint cap would exceed it.
    fast_filter = JointCommandFilter(home, safety, joint_safety, kinematics)
    fast_filter.target = np.asarray(home) + np.asarray([-10.0, -10.0, -10.0, -10.0, -10.0, 0.0])
    fast_filter.validate(fast_filter.target)
    previous_points = arm_points_mm(home)
    for _ in range(300):
        command = fast_filter.step(dt)
        points = arm_points_mm(command)
        speed = np.max(np.linalg.norm(points - previous_points, axis=1)) / dt
        # The step is scaled linearly in joint space, so the points can overshoot by a hair.
        assert speed <= DEFAULT_MAX_ARM_POINT_SPEED_MM_S * 1.001, speed
        previous_points = points
    assert fast_filter.limited_steps > 0, "arm-point speed limit never engaged"
    # 50 Hz re-targeting: measured_now + delta while the step is live, then hold.
    retarget = JointCommandFilter(home, safety, joint_safety, kinematics)
    retarget.set_target_from_action(small, home, until=10.0)
    moved = np.asarray(home) + np.asarray([0.3, 0.0, 0.0, 0.0, 0.0, 0.0])
    retarget.refresh_target(moved, now=9.0)
    assert np.allclose(retarget.target, moved + np.rad2deg(small[:6]))
    assert not retarget.stationary
    retarget.refresh_target(moved + 1.0, now=10.0)
    assert retarget.delta is None, "expired step delta was not cleared"
    assert retarget.stopping, "expired step did not start stopping"
    retarget.set_target_from_action(small, home, until=10.0)
    retarget.hold()
    assert retarget.delta is None
    # Tracking a moving lead: speed/accel stay capped, then expiry stops smoothly without reversing.
    track = JointCommandFilter(home, safety, joint_safety, kinematics)
    lead = np.radians([1.0, -0.5, 0.8, 0.0, 0.0, 0.0])
    now, previous, previous_velocity = 0.0, track.limiter.value.copy(), np.zeros(6)
    for step in range(60):
        if step % 3 == 0 and step < 45:  # a new 15 Hz policy step every third 50 Hz send
            track.set_target_from_action(np.r_[lead, 0.0], track.limiter.value, until=now + 1.0 / POLICY_RATE_HZ)
        track.refresh_target(track.limiter.value, now)
        current = np.asarray(track.step(dt))
        velocity = (current - previous) / dt
        assert np.all(np.abs(velocity) <= DEFAULT_MAX_JOINT_SPEED_DEG_S + 1e-6)
        assert np.all(np.abs(velocity - previous_velocity) <= DEFAULT_MAX_JOINT_ACCEL_DEG_S2 * dt + 1e-2 / dt)
        if step >= 45:
            assert np.all(velocity * np.sign(lead) >= -1e-3), "arm reversed while stopping"
        previous, previous_velocity, now = current, velocity, now + dt
    assert np.max(np.abs(previous_velocity)) > 0.0 or track.stationary
    for _ in range(200):
        track.refresh_target(track.limiter.value, now)
        track.step(dt)
        now += dt
    assert track.stationary, "expired step did not come to rest"
    assert fast_filter.stationary
    assert np.allclose(command, fast_filter.target)
    # A TCP-model output (metres/radians) read as joint deltas must stop.
    tcp_like = np.asarray([0.4, 0.15, 0.39, math.pi, 0.0, -math.pi / 2, 0.0])
    _expect_runtime_error(lambda: joint_filter.set_target_from_action(tcp_like, home), "delta guard did not trigger")
    _expect_runtime_error(
        lambda: joint_filter.validate(np.asarray(home) + np.asarray([95.0, 0, 0, 0, 0, 0])),
        "joint travel guard did not trigger",
    )
    _expect_runtime_error(
        lambda: joint_filter.validate(np.asarray(home) + np.asarray([0, 60.0, 0, 0, 0, 0])),
        "FK workspace guard did not trigger",
    )
    packet = modules.joint.build_tmrtc_joint_target(command)
    header, data, checksum_ok = modules.joint.unpack_outer_packet(packet)
    assert header == b"TMRTC"
    assert checksum_ok
    assert data.startswith(b"M,1,")
    assert np.allclose(struct.unpack("<6f", data[4:]), command, atol=1e-3)


def main() -> int:
    args = build_parser().parse_args()
    joint_space = args.action_space == "joint"
    task_prompts = JOINT_TASK_PROMPTS if joint_space else TASK_PROMPTS
    if args.prompt is None:
        args.prompt = task_prompts[0]
    print(f"Action space: {args.action_space}")
    print("Tasks (press the number in the rollout window while stopped):")
    for number, prompt in enumerate(task_prompts, start=1):
        print(f"  {number}. {prompt}")
    print(f"Current task: {args.prompt}")
    if args.prompt not in task_prompts:
        print("WARNING: the current task is not one of the training prompts for this action space.")
    modules = load_hardware_modules(args.teleop_root)
    if args.self_test:
        run_self_test(modules)
        return 0
    if args.hold_only and not args.enable_actuation:
        print("--hold-only requires --enable-actuation", file=sys.stderr)
        return 2
    numeric_limits = (
        args.max_linear_speed_mm_s,
        args.max_linear_accel_mm_s2,
        args.max_angular_speed_deg_s,
        args.max_angular_accel_deg_s2,
        args.inference_timeout_seconds,
        args.max_joint_speed_deg_s,
        args.max_joint_accel_deg_s2,
        args.max_policy_delta_deg,
        args.max_joint_travel_deg,
        args.max_arm_point_speed_mm_s,
    )
    if args.max_arm_point_speed_mm_s >= TMFLOW_REDUCED_SPEED_LIMIT_MM_S:
        print(
            f"--max-arm-point-speed-mm-s must be below TMflow's {TMFLOW_REDUCED_SPEED_LIMIT_MM_S:.0f} mm/s "
            "reduced-speed stop",
            file=sys.stderr,
        )
        return 2
    if args.overlap_steps is None:
        args.overlap_steps = DEFAULT_JOINT_OVERLAP_STEPS if joint_space else 0
    if not 0 <= args.overlap_steps < POLICY_HORIZON:
        print(f"--overlap-steps must be between 0 and {POLICY_HORIZON - 1}", file=sys.stderr)
        return 2
    if args.overlap_steps and not joint_space:
        print("--overlap-steps is only supported with --action-space joint", file=sys.stderr)
        return 2
    if not all(math.isfinite(value) and value > 0.0 for value in numeric_limits):
        print("all speed, acceleration, and timeout values must be positive", file=sys.stderr)
        return 2

    if joint_space:
        workspace_min, workspace_max = JOINT_WORKSPACE_MIN_ROBOTBASE_MM, JOINT_WORKSPACE_MAX_ROBOTBASE_MM
    else:
        workspace_min, workspace_max = tuple(modules.xyz.WORKSPACE_MIN_ROBOTBASE_MM), rollout_workspace_max(modules)
    safety = SafetyConfig(
        workspace_min,
        workspace_max,
        args.max_linear_speed_mm_s,
        args.max_linear_accel_mm_s2,
        args.max_angular_speed_deg_s,
        args.max_angular_accel_deg_s2,
        lock_orientation=not args.enable_policy_orientation,
    )
    joint_safety = (
        JointSafetyConfig(
            args.max_joint_speed_deg_s,
            args.max_joint_accel_deg_s2,
            args.max_policy_delta_deg,
            args.max_joint_travel_deg,
            args.max_arm_point_speed_mm_s,
        )
        if joint_space
        else None
    )
    kinematics: JointKinematics | None = None

    policy = (
        UnusedPolicy()
        if args.hold_only
        else websocket_client_policy.WebsocketClientPolicy(
            host=args.policy_host,
            port=args.policy_port,
        )
    )
    keyboard = RolloutKeyboard(
        modules.xyz.pygame,
        actuation_enabled=args.enable_actuation,
        table_serial=args.table_camera,
        wrist_serial=args.wrist_camera,
        prompt=args.prompt,
        task_prompts=task_prompts,
        action_space=args.action_space,
    )
    cameras = modules.collection.DualCameraRig(args.table_camera, args.wrist_camera)
    exposure: CameraExposure | None = None
    gripper_client = None
    gripper: RolloutGripper | None = None
    tmrts_sock: socket.socket | None = None
    tmrtc_sock: socket.socket | None = None
    feedback: FeedbackReceiver | None = None
    inference: InferenceWorker | None = None
    runtime: RolloutRuntime | None = None
    run_log: JointRunLog | None = None
    episode_log: EpisodeLog | None = None

    try:
        keyboard.__enter__()
        cameras.start()
        exposure = CameraExposure(modules.collection.rs, cameras, args.camera_exposure)
        exposure.apply()
        gripper_client, gripper = initialize_gripper(
            modules,
            allow_activation=args.enable_actuation,
        )

        if args.enable_actuation:
            print("Live mode uses a software stop only; keep the physical E-stop accessible.")
            print("Select RobotBase, verify the TCP/workspace, and press Play on the robot.")
            input("Press Enter to arm live TMRTC access (Ctrl+C cancels): ")

        print(f"Connecting to robot at {args.robot_ip} and waiting for a stable pose...")
        tmrts_sock = socket.create_connection((args.robot_ip, modules.xyz.TMRTS_PORT), timeout=5.0)
        tmrts_sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        extra_items = TMRTS_TORQUE_ITEMS if joint_space and not args.no_tmrts_torque else ()
        send_rollout_tmrts_setup(tmrts_sock, modules, extra_items)
        try:
            start_state = modules.hold.capture_stable_state(tmrts_sock, discard_queued=False)
        except RuntimeError as exc:
            if extra_items and "TMRTS command failed" in str(exc):
                names = ", ".join(name.decode() for name in extra_items)
                raise RuntimeError(f"{exc} (requested {names}; rerun with --no-tmrts-torque)") from exc
            raise
        modules.hold.check_robot_base(start_state)
        safety.validate_target(start_state.base_pose, measured=True)
        if joint_space:
            kinematics = JointKinematics.calibrate(start_state.joints, start_state.base_pose)
            raw_error = np.linalg.norm(
                flange_transform(start_state.joints)[:3, 3] - np.asarray(start_state.base_pose[:3])
            )
            print(
                "FK TCP offset (flange frame, mm): "
                + np.array2string(kinematics.tcp_offset_flange_mm, precision=2)
                + f"; uncalibrated FK error {raw_error:.1f} mm"
            )
        if joint_space:
            run_log = JointRunLog(args.log_dir)
            print(f"Logging TMRTS readings to {run_log.feedback_path} and sends to {run_log.sends_path}")
        feedback = FeedbackReceiver(tmrts_sock, modules, start_state, safety, kinematics, run_log, extra_items)
        feedback.start()
        if extra_items:
            deadline = time.monotonic() + 1.0
            while not feedback.latest_extra and time.monotonic() < deadline:
                time.sleep(0.02)
            extra = feedback.latest_extra
            for name in extra_items:
                values = extra.get(name)
                text = np.array2string(np.asarray(values), precision=1) if values else "NOT RECEIVED"
                print(f"TMRTS {name.decode()}: {text}")

        if args.enable_actuation:
            tmrtc_sock = socket.create_connection((args.robot_ip, modules.xyz.TMRTC_PORT), timeout=5.0)
            tmrtc_sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            tmrtc_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        episode_log = EpisodeLog(
            args.log_dir,
            {
                "action_space": args.action_space,
                "actuation": "live" if args.enable_actuation else "prediction-only",
                "overlap_steps": args.overlap_steps,
                "camera_exposure": args.camera_exposure,
                "max_joint_speed_deg_s": args.max_joint_speed_deg_s if joint_space else "",
                "max_arm_point_speed_mm_s": args.max_arm_point_speed_mm_s if joint_space else "",
                "feedback_log": str(run_log.feedback_path) if run_log is not None else "",
                "sends_log": str(run_log.sends_path) if run_log is not None and args.enable_actuation else "",
            },
        )
        print(f"Episodes are recorded in {episode_log.path}; after each stop press Up (success) or Down (fail).")
        source = ObservationSource(feedback, cameras, gripper, args.prompt, args.action_space)
        inference = InferenceWorker(policy, source)
        runtime = RolloutRuntime(
            modules,
            keyboard,
            cameras,
            gripper,
            tmrts_sock,
            feedback,
            tmrtc_sock,
            inference,
            safety,
            actuation_enabled=args.enable_actuation,
            hold_only=args.hold_only,
            inference_timeout_seconds=args.inference_timeout_seconds,
            capture_dir=args.capture_dir,
            action_space=args.action_space,
            task_prompts=task_prompts,
            joint_safety=joint_safety,
            kinematics=kinematics,
            settle_before_inference=args.settle_before_inference,
            overlap_steps=args.overlap_steps,
            run_log=run_log,
            episode_log=episode_log,
        )
        if not args.hold_only:
            warm_up_policy(policy, source, keyboard, WARM_UP_TIMEOUT_SECONDS)
        print(
            "Ready. Click the 'TM7S OpenPI Rollout' window, "
            f"press 1-{len(task_prompts)} to pick a task, then S to start."
        )
        runtime.run()
        runtime.software_stop("rollout window closed")
        return 0
    except KeyboardInterrupt:
        print("Interrupted by user.")
        return 130
    except Exception as exc:
        print(f"TM7S rollout failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if runtime is not None and runtime.mode_active:
            try:
                runtime.software_stop("rollout shutting down")
            except Exception as exc:
                print(f"WARNING: could not confirm TMRTC stop: {exc}", file=sys.stderr)
        if inference is not None:
            inference.stop()
        if runtime is not None:
            runtime.close()
        if tmrtc_sock is not None:
            tmrtc_sock.close()
        active_feedback = runtime.feedback if runtime is not None else feedback
        if active_feedback is not None:
            with contextlib.suppress(Exception):
                active_feedback.stop()
        if run_log is not None:
            run_log.close()
        if tmrts_sock is not None:
            try:
                tmrts_sock.settimeout(1.0)
                tmrts_sock.sendall(modules.xyz.build_tmrts_packet(b"2,7,0"))
            except OSError:
                pass
            tmrts_sock.close()
        if exposure is not None:
            exposure.restore()
        cameras.stop()
        if gripper is not None:
            gripper.request_stop()
            gripper.join(1.5)
        if gripper_client is not None:
            gripper_client.close()
        keyboard.__exit__(None, None, None)


if __name__ == "__main__":
    raise SystemExit(main())
