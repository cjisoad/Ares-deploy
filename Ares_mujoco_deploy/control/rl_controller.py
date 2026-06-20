from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from sim.ares_constants import JOINT_ORDER, STAND_POSE


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = (
    ROOT
    / "archive"
    / "rl_training"
    / "logs"
    / "rsl_rl"
    / "ares_flat"
    / "2026-06-12_17-23-30"
    / "exported"
    / "policy.onnx"
)

RL_DEFAULT_JOINT_POS = STAND_POSE.astype(np.float32)
RL_ACTION_SCALE = np.array(
    [0.125 if name.endswith("_hip_base_joint") else 0.25 for name in JOINT_ORDER],
    dtype=np.float32,
)


@dataclass
class RLControlConfig:
    policy_path: Path = DEFAULT_POLICY_PATH
    policy_dt: float = 0.02
    kp: float = 60.0
    kd: float = 6.0
    action_clip: float = 100.0
    obs_clip: float = 100.0
    command_clip: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.5, 0.8], dtype=np.float32))


class RLController:
    """Ares flat-ground RSL-RL ONNX policy wrapper.

    Observation layout follows the Ares Flat task:
    base_ang_vel * 0.25, projected_gravity, velocity_commands,
    joint_pos - default_joint_pos, joint_vel * 0.05, previous raw actions.
    """

    def __init__(self, config: RLControlConfig | None = None, joint_ranges: np.ndarray | None = None) -> None:
        self.config = config or RLControlConfig()
        self.policy_path = Path(self.config.policy_path)
        if not self.policy_path.is_file():
            raise FileNotFoundError(f"Cannot find RL policy: {self.policy_path}")
        try:
            import onnxruntime as ort
        except ModuleNotFoundError as exc:
            raise RuntimeError("RL control requires the optional Python package 'onnxruntime'.") from exc

        self.session = ort.InferenceSession(str(self.policy_path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.last_action = np.zeros(12, dtype=np.float32)
        self.last_target = RL_DEFAULT_JOINT_POS.copy()
        self.last_policy_time = -np.inf
        self.joint_ranges = None if joint_ranges is None else np.asarray(joint_ranges, dtype=np.float32).reshape(12, 2)

    def reset(self) -> None:
        self.last_action[:] = 0.0
        self.last_target = RL_DEFAULT_JOINT_POS.copy()
        self.last_policy_time = -np.inf

    def target(self, sim_state: dict[str, np.ndarray | float], command: np.ndarray) -> np.ndarray:
        timestamp = float(sim_state["time"])
        if timestamp - self.last_policy_time + 1.0e-9 >= self.config.policy_dt:
            obs = self._observation(sim_state, command)
            action = self.session.run([self.output_name], {self.input_name: obs.reshape(1, -1)})[0]
            action = np.asarray(action, dtype=np.float32).reshape(12)
            action = np.clip(action, -self.config.action_clip, self.config.action_clip)
            self.last_action = action
            self.last_target = RL_DEFAULT_JOINT_POS + action * RL_ACTION_SCALE
            if self.joint_ranges is not None:
                self.last_target = np.clip(self.last_target, self.joint_ranges[:, 0], self.joint_ranges[:, 1])
            self.last_policy_time = timestamp
        return self.last_target.astype(np.float32)

    def _observation(self, sim_state: dict[str, np.ndarray | float], command: np.ndarray) -> np.ndarray:
        base_ang_vel = np.asarray(sim_state["base_omega"], dtype=np.float32).reshape(3) * 0.25
        projected_gravity = self._projected_gravity(np.asarray(sim_state["base_rpy"], dtype=np.float32).reshape(3))
        velocity_command = np.asarray(command, dtype=np.float32).reshape(3)
        velocity_command = np.clip(velocity_command, -self.config.command_clip, self.config.command_clip)
        joint_pos_rel = np.asarray(sim_state["joint_pos"], dtype=np.float32).reshape(12) - RL_DEFAULT_JOINT_POS
        joint_vel = np.asarray(sim_state["joint_vel"], dtype=np.float32).reshape(12) * 0.05
        obs = np.concatenate(
            [
                base_ang_vel,
                projected_gravity,
                velocity_command,
                joint_pos_rel,
                joint_vel,
                self.last_action,
            ]
        ).astype(np.float32)
        return np.clip(obs, -self.config.obs_clip, self.config.obs_clip)

    @staticmethod
    def _projected_gravity(base_rpy: np.ndarray) -> np.ndarray:
        roll, pitch, yaw = base_rpy
        cr = np.cos(roll)
        sr = np.sin(roll)
        cp = np.cos(pitch)
        sp = np.sin(pitch)
        cy = np.cos(yaw)
        sy = np.sin(yaw)
        rotation = np.array(
            [
                [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ],
            dtype=np.float32,
        )
        return rotation.T @ np.array([0.0, 0.0, -1.0], dtype=np.float32)
