from __future__ import annotations

import threading
import time
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np

from robot_io.rs02.config import require_section
from robot_io.rs02.controller import ChannelConfig, MotorConfig, RS02CanHubController
from robot_io.rs02.protocol import (
    KD_MAX,
    KP_MAX,
    T_MAX,
    TimedMotorFeedback,
    MitCommand,
    clamp,
)
from robot_io.rs02.zero_all_legs import ZeroConfig, build_zero_targets, drive_all_to_zero
from robot_io.types import MitJointCommand, RobotState
from sim.ares_constants import CROUCH_POSE, JOINT_ORDER


ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT / "assets" / "Ares.xml"


@dataclass(frozen=True)
class JointMotorMapping:
    joint_name: str
    motor_name: str
    motor_id: int
    enabled: bool
    sign: float
    zero_offset: float
    joint_min: float | None
    joint_max: float | None
    motor_min: float | None
    motor_max: float | None
    zero_joint_angle: float

    def joint_to_motor_angle(self, angle: float) -> float:
        return self.sign * (angle - self.zero_joint_angle) + self.zero_offset

    def motor_to_joint_angle(self, angle: float) -> float:
        return self.sign * (angle - self.zero_offset) + self.zero_joint_angle

    def joint_to_motor_velocity(self, velocity: float) -> float:
        return self.sign * velocity

    def motor_to_joint_velocity(self, velocity: float) -> float:
        return self.sign * velocity

    def joint_to_motor_torque(self, torque: float) -> float:
        return self.sign * torque

    def motor_to_joint_torque(self, torque: float) -> float:
        return self.sign * torque

    def clamp_joint_angle(self, angle: float) -> float:
        if self.joint_min is not None:
            angle = max(self.joint_min, angle)
        if self.joint_max is not None:
            angle = min(self.joint_max, angle)
        return angle


def wrap_angle_near(angle: float, reference: float) -> float:
    return float(reference + math.remainder(float(angle) - float(reference), 2.0 * math.pi))


def build_mappings(config: dict[str, Any]) -> list[JointMotorMapping]:
    joints = require_section(config, "joints")
    state = require_section(config, "state")
    motor_zero_pose = str(state.get("motor_zero_pose", "crouch"))
    if motor_zero_pose != "crouch":
        raise ValueError("Only motor_zero_pose='crouch' is supported")
    mappings: list[JointMotorMapping] = []
    seen_motor_ids: set[int] = set()
    for joint_index, joint_name in enumerate(JOINT_ORDER):
        cfg = joints.get(joint_name)
        if not isinstance(cfg, dict):
            raise ValueError(f"Missing RS02 joint mapping for {joint_name}")
        motor_id = int(cfg["motor_id"]) & 0xFF
        if motor_id == 0:
            raise ValueError(f"Invalid motor ID 0 for {joint_name}")
        if motor_id in seen_motor_ids:
            raise ValueError(f"Duplicate motor ID 0x{motor_id:02X}")
        seen_motor_ids.add(motor_id)
        mappings.append(
            JointMotorMapping(
                joint_name=joint_name,
                motor_name=str(cfg.get("motor_name", joint_name)),
                motor_id=motor_id,
                enabled=bool(cfg.get("enabled", False)),
                sign=float(cfg.get("sign", 1.0)),
                zero_offset=float(cfg.get("zero_offset", 0.0)),
                joint_min=None if cfg.get("joint_min") is None else float(cfg["joint_min"]),
                joint_max=None if cfg.get("joint_max") is None else float(cfg["joint_max"]),
                motor_min=None if cfg.get("motor_min") is None else float(cfg["motor_min"]),
                motor_max=None if cfg.get("motor_max") is None else float(cfg["motor_max"]),
                zero_joint_angle=float(cfg.get("zero_joint_angle", CROUCH_POSE[joint_index])),
            )
        )
    return mappings


def build_motor_configs(mappings: list[JointMotorMapping], default_kd: float) -> dict[int, MotorConfig]:
    result: dict[int, MotorConfig] = {}
    for mapping in mappings:
        result[mapping.motor_id] = MotorConfig(
            name=mapping.motor_name,
            motor_id=mapping.motor_id,
            enabled=mapping.enabled,
            default_command=MitCommand(kd=default_kd),
            angle_min=mapping.motor_min,
            angle_max=mapping.motor_max,
        )
    return result


def build_channels(config: dict[str, Any]) -> tuple[ChannelConfig, ...]:
    interface = require_section(config, "interface")
    channels_cfg = interface.get("channels")
    if not isinstance(channels_cfg, dict):
        raise ValueError("RS02 CANHub live backend requires interface.channels")
    names = (
        ("lf", "Left Front"),
        ("rf", "Right Front"),
        ("lb", "Left Rear"),
        ("rb", "Right Rear"),
    )
    channels: list[ChannelConfig] = []
    for key, display_name in names:
        section = channels_cfg.get(key)
        if not isinstance(section, dict):
            raise ValueError(f"Missing RS02 CANHub channel config: interface.channels.{key}")
        motor_ids = section.get("motor_ids")
        if not isinstance(motor_ids, list | tuple) or not motor_ids:
            raise ValueError(f"interface.channels.{key}.motor_ids must be a non-empty list")
        channels.append(
            ChannelConfig(
                interface=str(section["interface"]),
                motor_ids=tuple(int(motor_id) & 0xFF for motor_id in motor_ids),
                name=str(section.get("name", display_name)),
            )
        )
    return tuple(channels)


def build_zero_config(config: dict[str, Any]) -> ZeroConfig:
    zeroing = config.get("zeroing", {})
    if zeroing is None:
        zeroing = {}
    if not isinstance(zeroing, dict):
        raise ValueError("RS02 zeroing config must be a mapping")
    values: dict[str, float | int] = {}
    key_map = {
        "control_hz": "control_hz",
        "status_hz": "status_hz",
        "max_velocity": "max_velocity_rad_s",
        "max_velocity_rad_s": "max_velocity_rad_s",
        "max_acceleration": "max_acceleration_rad_s2",
        "max_acceleration_rad_s2": "max_acceleration_rad_s2",
        "kp": "kp",
        "kd": "kd",
        "target_tolerance": "target_tolerance",
        "velocity_tolerance": "velocity_tolerance",
        "feedback_timeout": "feedback_timeout",
        "stall_timeout": "stall_timeout",
        "post_zero_damping": "post_zero_damping_s",
        "post_zero_damping_s": "post_zero_damping_s",
        "settle_count": "settle_count",
        "progress_epsilon": "progress_epsilon",
    }
    for key, target in key_map.items():
        if key in zeroing and zeroing[key] is not None:
            values[target] = zeroing[key]
    return ZeroConfig(**values)


def build_enabled_zero_targets(config: dict[str, Any]):
    channels = build_channels(config)
    enabled_motor_ids = {mapping.motor_id for mapping in build_mappings(config) if mapping.enabled}
    enabled_channels = tuple(
        ChannelConfig(
            interface=channel.interface,
            motor_ids=tuple(motor_id for motor_id in channel.motor_ids if (int(motor_id) & 0xFF) in enabled_motor_ids),
            name=channel.name,
        )
        for channel in channels
    )
    enabled_channels = tuple(channel for channel in enabled_channels if channel.motor_ids)
    return build_zero_targets(enabled_channels)


class RS02HardwareBackend:
    """12-joint Ares backend for RS02 MIT motors.

    Dry-run is the default. Live mode is only used when explicitly requested by
    the caller.
    """

    def __init__(
        self,
        config: dict[str, Any],
        *,
        live: bool = False,
        model_path: Path = MODEL_PATH,
    ) -> None:
        self.config = config
        self.live = live
        import mujoco

        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.dof_num = 12
        self.step_count = 0
        self.timestamp = 0.0
        self.mappings = build_mappings(config)
        self.mapping_by_motor_id = {mapping.motor_id: mapping for mapping in self.mappings}
        self.mapping_by_joint_name = {mapping.joint_name: mapping for mapping in self.mappings}
        self.command = MitJointCommand.from_arrays(
            self.dof_num,
            kp=np.zeros(self.dof_num, dtype=np.float32),
            q_des=CROUCH_POSE,
            kd=np.zeros(self.dof_num, dtype=np.float32),
        )
        self.motor_pos = np.array(
            [mapping.joint_to_motor_angle(float(CROUCH_POSE[index])) for index, mapping in enumerate(self.mappings)],
            dtype=np.float32,
        )
        self.joint_pos = CROUCH_POSE.copy()
        self.joint_vel = np.zeros(self.dof_num, dtype=np.float32)
        self.joint_tau = np.zeros(self.dof_num, dtype=np.float32)
        self.base_pos = np.zeros(3, dtype=np.float32)
        self.base_pos[2] = float(require_section(config, "state").get("base_height", 0.0))
        self.base_rpy = np.zeros(3, dtype=np.float32)
        self.base_omega = np.zeros(3, dtype=np.float32)
        self.base_acc = np.zeros(3, dtype=np.float32)
        self._running = False
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._thread_error: BaseException | None = None

        interface = require_section(config, "interface")
        safety = require_section(config, "safety")
        self.rate_hz = float(interface.get("rate_hz", 100.0))
        self.dt = 1.0 / max(1.0, self.rate_hz)
        self.feedback_timeout = float(safety.get("feedback_timeout", 0.25))
        self.command_timeout = float(safety.get("command_timeout", 0.25))
        self.default_kd = float(safety.get("default_damping_kd", 0.2))
        self.last_command_time = time.monotonic()
        self.channels = build_channels(config)
        self.zero_config = build_zero_config(config)
        self.zeroing_enabled = bool(config.get("zeroing", {}).get("enabled", True))
        self.controller: RS02CanHubController | None = None
        if self.live:
            self.controller = RS02CanHubController(
                channels=self.channels,
                master_id=int(interface.get("master_id", 0xFD)),
                rate_hz=max(self.rate_hz, self.zero_config.control_hz),
                bitrate=int(interface.get("bitrate", 1_000_000)),
                auto_configure=bool(interface.get("auto_configure", True)),
                motor_configs=build_motor_configs(self.mappings, self.default_kd),
            )

    def start(self) -> None:
        self._running = True
        self.last_command_time = time.monotonic()
        if not self.live:
            return
        assert self.controller is not None
        self.controller.start()
        if self.zeroing_enabled:
            targets = build_enabled_zero_targets(self.config)
            if not targets:
                self.controller.stop()
                self._running = False
                raise RuntimeError("RS02 zeroing requires at least one enabled motor")
            result = drive_all_to_zero(self.controller, targets, self.zero_config)
            if not result.ok:
                self.controller.stop()
                self._running = False
                raise RuntimeError(f"RS02 zeroing failed: {result.reason} ({result.completed}/{result.total})")
        self._update_live_feedback()
        self.joint_pos = CROUCH_POSE.copy()

    def stop(self) -> None:
        self._running = False
        if self.controller is not None:
            self.controller.stop()
        self._raise_thread_error()

    def close(self) -> None:
        self.stop()

    def is_running(self) -> bool:
        return self._running

    def set_mit_command(
        self,
        kp: np.ndarray,
        q_des: np.ndarray,
        kd: np.ndarray,
        dq_des: np.ndarray | None = None,
        tau_ff: np.ndarray | None = None,
    ) -> None:
        command = MitJointCommand.from_arrays(self.dof_num, kp, q_des, kd, dq_des, tau_ff)
        with self._lock:
            self.command = command
            self.last_command_time = time.monotonic()
        if self.live and self.controller is not None:
            for joint_index, mapping in enumerate(self.mappings):
                if not mapping.enabled:
                    continue
                motor_command = self._joint_command_to_motor(mapping, joint_index, command)
                interface = self._interface_for_motor(mapping.motor_id)
                self.controller.set_motor(interface, mapping.motor_id, **motor_command.__dict__)

    def get_state(self) -> dict[str, np.ndarray | float]:
        self._raise_thread_error()
        if self.live and self.controller is not None:
            self._update_live_feedback()
        state = RobotState(
            time=float(self.timestamp),
            base_pos=self.base_pos.copy(),
            base_rpy=self.base_rpy.copy(),
            base_omega=self.base_omega.copy(),
            base_acc=self.base_acc.copy(),
            joint_pos=self.joint_pos.copy(),
            joint_vel=self.joint_vel.copy(),
            joint_tau=self.joint_tau.copy(),
        )
        return state.as_dict()

    def step(self) -> dict[str, np.ndarray | float]:
        self._raise_thread_error()
        if self.live and time.monotonic() - self.last_command_time > self.command_timeout:
            self._send_damping_command()
        if not self.live:
            self._step_dry_run()
        else:
            self._update_live_feedback()
        self.step_count += 1
        self.timestamp = self.step_count * self.dt
        return self.get_state()

    def _joint_command_to_motor(
        self,
        mapping: JointMotorMapping,
        joint_index: int,
        command: MitJointCommand,
    ) -> MitCommand:
        q_des = mapping.clamp_joint_angle(float(command.q_des[joint_index]))
        motor_angle = mapping.joint_to_motor_angle(q_des)
        motor_angle = wrap_angle_near(motor_angle, float(self.motor_pos[joint_index]))
        return MitCommand(
            torque=clamp(mapping.joint_to_motor_torque(float(command.tau_ff[joint_index])), -T_MAX, T_MAX),
            angle=motor_angle,
            speed=mapping.joint_to_motor_velocity(float(command.dq_des[joint_index])),
            kp=clamp(float(command.kp[joint_index]), 0.0, KP_MAX),
            kd=clamp(float(command.kd[joint_index]), 0.0, KD_MAX),
        )

    def _step_dry_run(self) -> None:
        with self._lock:
            command = self.command
        alpha = float(require_section(self.config, "dry_run").get("tracking_alpha", 1.0))
        next_pos = self.joint_pos + alpha * (command.q_des - self.joint_pos)
        self.joint_vel = ((next_pos - self.joint_pos) / max(self.dt, 1.0e-6)).astype(np.float32)
        self.joint_pos = next_pos.astype(np.float32)
        for index, mapping in enumerate(self.mappings):
            self.motor_pos[index] = mapping.joint_to_motor_angle(float(self.joint_pos[index]))
        self.joint_tau = (
            command.kp * (command.q_des - self.joint_pos)
            + command.kd * (command.dq_des - self.joint_vel)
            + command.tau_ff
        ).astype(np.float32)

    def _update_live_feedback(self) -> None:
        assert self.controller is not None
        now = time.monotonic()
        for index, mapping in enumerate(self.mappings):
            timed = self.controller.get_timed_feedback(mapping.motor_id)
            if timed is None:
                continue
            if now - timed.updated_at > self.feedback_timeout:
                continue
            self._apply_feedback(index, mapping, timed)

    def _apply_feedback(self, index: int, mapping: JointMotorMapping, timed: TimedMotorFeedback) -> None:
        value = timed.value
        self.motor_pos[index] = value.angle
        wrapped_angle = wrap_angle_near(value.angle, mapping.zero_offset)
        self.joint_pos[index] = mapping.motor_to_joint_angle(wrapped_angle)
        self.joint_vel[index] = mapping.motor_to_joint_velocity(value.speed)
        self.joint_tau[index] = mapping.motor_to_joint_torque(value.torque)

    def _send_damping_command(self) -> None:
        if self.controller is None:
            return
        for mapping in self.mappings:
            if not mapping.enabled:
                continue
            self.controller.set_motor(self._interface_for_motor(mapping.motor_id), mapping.motor_id, kd=self.default_kd)

    def _interface_for_motor(self, motor_id: int) -> str:
        motor_id = int(motor_id) & 0xFF
        for channel in self.channels:
            if motor_id in {int(value) & 0xFF for value in channel.motor_ids}:
                return channel.interface
        raise ValueError(f"Motor ID 0x{motor_id:02X} is not present in CANHub channels")

    def _raise_thread_error(self) -> None:
        if self._thread_error is not None:
            raise RuntimeError("RS02 hardware backend thread failed") from self._thread_error

    def __enter__(self) -> "RS02HardwareBackend":
        self.start()
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
