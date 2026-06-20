from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
from enum import Enum

import numpy as np

from control.config import PositionControlCommand, PositionControlConfig
from control.rl_controller import RLControlConfig, RLController
from robot_io.types import RobotBackend
from sim.ares_constants import CROUCH_POSE, JOINT_ORDER, STAND_POSE


class AresState(Enum):
    DROPPING = "dropping"
    INITIAL = "initial"
    STANDING = "standing"
    STAND = "stand"
    DAMPING = "damping"
    POSITION = "position"
    RL = "rl"
    CROUCHING = "crouching"
    CROUCH = "crouch"


@dataclass
class AresStateMachineConfig:
    drop_duration: float = 2.0
    stand_duration: float = 3.0
    crouch_duration: float = 3.0
    kp: float = 45.0
    kd: float = 2.0
    damping_kp: float = 25.0
    damping_kd: float = 3.0
    position: PositionControlConfig = field(default_factory=PositionControlConfig)
    rl: RLControlConfig = field(default_factory=RLControlConfig)


class AresStateMachine:
    def __init__(
        self,
        sim: RobotBackend,
        config: AresStateMachineConfig | None = None,
        *,
        initial_state: AresState = AresState.DROPPING,
    ) -> None:
        from control.position_controller import PositionController

        self.sim = sim
        self.config = config or AresStateMachineConfig()
        self.state = initial_state
        self.state_start_time = self.sim.timestamp
        self.transition_start_pos = CROUCH_POSE.copy()
        self.commanded_pos = CROUCH_POSE.copy()
        self.position_command = PositionControlCommand.zero()
        self.rl_command = np.zeros(3, dtype=np.float32)
        self.rl_controller: RLController | None = None
        self.last_rl_target = STAND_POSE.copy()
        self.position_controller = PositionController(sim.model, self.config.position)
        self.last_position_target = STAND_POSE.copy()
        self.last_position_contacts = np.ones(4, dtype=np.int32)
        self.position_heading_target = 0.0
        self.position_unwrapped_yaw = 0.0
        self.position_last_wrapped_yaw = 0.0
        self.position_yaw_command_active = False
        self.last_effective_yaw_rate = 0.0
        self.damping_hold_pos = CROUCH_POSE.copy()
        self._set_initial_command()

    def _set_initial_command(self) -> None:
        if self.state == AresState.DROPPING:
            self._set_zero_torque(CROUCH_POSE)
            return
        if self.state in (AresState.INITIAL, AresState.CROUCH):
            self._set_hold_command(CROUCH_POSE)
            return
        if self.state == AresState.STAND:
            self.commanded_pos = STAND_POSE.copy()
            self._set_hold_command(STAND_POSE)
            return
        if self.state == AresState.DAMPING:
            self.damping_hold_pos = self.sim.get_state()["joint_pos"].copy()
            self._set_damping_hold_command()
            return
        raise ValueError(f"Unsupported initial state: {self.state.value}")

    def request_stand(self) -> bool:
        if self.state not in (
            AresState.INITIAL,
            AresState.STAND,
            AresState.DAMPING,
            AresState.CROUCH,
            AresState.POSITION,
            AresState.RL,
            AresState.CROUCHING,
        ):
            return False
        self.transition_start_pos = self.sim.get_state()["joint_pos"].copy()
        self.commanded_pos = self.transition_start_pos.copy()
        self._enter(AresState.STANDING)
        return True

    def request_damping(self) -> bool:
        if self.state == AresState.DROPPING:
            return False
        self.enter_damping_mode()
        return True

    def request_position(self, command: PositionControlCommand | None = None) -> bool:
        if self.state != AresState.STAND:
            return False
        self.enter_position_mode(command)
        return True

    def request_rl(self, command: np.ndarray | None = None) -> bool:
        if self.state != AresState.STAND:
            return False
        self.enter_rl_mode(command)
        return True

    def step(self) -> dict[str, np.ndarray | float]:
        if self.state == AresState.DROPPING:
            self._set_zero_torque(CROUCH_POSE)
            state = self.sim.step()
            if self._state_elapsed() >= self.config.drop_duration:
                self._enter(AresState.INITIAL)
            return state

        if self.state == AresState.INITIAL:
            self._set_hold_command(CROUCH_POSE)
            return self.sim.step()

        if self.state == AresState.STANDING:
            alpha = self._transition_alpha(self._state_elapsed(), self.config.stand_duration)
            self.commanded_pos = (1.0 - alpha) * self.transition_start_pos + alpha * STAND_POSE
            self._set_hold_command(self.commanded_pos)
            state = self.sim.step()
            if alpha >= 1.0:
                self.commanded_pos = STAND_POSE.copy()
                self._enter(AresState.STAND)
            return state

        if self.state == AresState.POSITION:
            sim_state = self.sim.get_state()
            current_joint_pos = sim_state["joint_pos"]
            position_command = self._stabilized_position_command(sim_state)
            if np.allclose(position_command.horizontal_velocity, 0.0):
                target, _contacts = self.position_controller.in_place_step(
                    self.sim.step_count,
                    current_joint_pos,
                    position_command,
                    sim_state["base_rpy"],
                )
            else:
                target, _contacts = self.position_controller.step(
                    self.sim.step_count,
                    current_joint_pos,
                    position_command,
                    sim_state["base_rpy"],
                )
            self.last_position_target = target.copy()
            self.last_position_contacts = _contacts.copy()
            self.sim.set_mit_command(
                kp=np.full(self.sim.dof_num, self.config.position.kp, dtype=np.float32),
                q_des=target,
                kd=np.full(self.sim.dof_num, self.config.position.kd, dtype=np.float32),
            )
            return self.sim.step()

        if self.state == AresState.DAMPING:
            self._set_damping_hold_command()
            return self.sim.step()

        if self.state == AresState.RL:
            if self.rl_controller is None:
                self.rl_controller = RLController(self.config.rl, joint_ranges=self._joint_ranges())
            sim_state = self.sim.get_state()
            target = self.rl_controller.target(sim_state, self.rl_command)
            self.last_rl_target = target.copy()
            self.sim.set_mit_command(
                kp=np.full(self.sim.dof_num, self.config.rl.kp, dtype=np.float32),
                q_des=target,
                kd=np.full(self.sim.dof_num, self.config.rl.kd, dtype=np.float32),
            )
            return self.sim.step()

        if self.state == AresState.CROUCHING:
            alpha = self._transition_alpha(self._state_elapsed(), self.config.crouch_duration)
            self.commanded_pos = (1.0 - alpha) * self.transition_start_pos + alpha * CROUCH_POSE
            self._set_hold_command(self.commanded_pos)
            state = self.sim.step()
            if alpha >= 1.0:
                self.commanded_pos = CROUCH_POSE.copy()
                self._enter(AresState.CROUCH)
            return state

        if self.state == AresState.CROUCH:
            self._set_hold_command(CROUCH_POSE)
            return self.sim.step()

        self._set_hold_command(STAND_POSE)
        return self.sim.step()

    def _enter(self, state: AresState) -> None:
        self.state = state
        self.state_start_time = self.sim.timestamp

    def _state_elapsed(self) -> float:
        return self.sim.timestamp - self.state_start_time

    def _set_zero_torque(self, q_des: np.ndarray) -> None:
        zero = np.zeros(self.sim.dof_num, dtype=np.float32)
        self.sim.set_mit_command(kp=zero, q_des=q_des, kd=zero)

    def _set_hold_command(self, q_des: np.ndarray) -> None:
        kp = np.full(self.sim.dof_num, self.config.kp, dtype=np.float32)
        kd = np.full(self.sim.dof_num, self.config.kd, dtype=np.float32)
        self.sim.set_mit_command(kp=kp, q_des=q_des, kd=kd)

    def enter_position_mode(self, command: PositionControlCommand | None = None) -> None:
        default_height = float(self.position_controller.default_stance[2].mean())
        self.position_command = command or PositionControlCommand.zero(height=default_height)
        if self.position_command.height == 0.0:
            self.position_command.height = default_height
        self.position_controller.reset(self.sim.get_state()["joint_pos"])
        current_yaw = float(self.sim.get_state()["base_rpy"][2])
        self.position_heading_target = current_yaw
        self.position_unwrapped_yaw = current_yaw
        self.position_last_wrapped_yaw = current_yaw
        self.position_yaw_command_active = abs(float(self.position_command.yaw_rate)) > self.config.position.turn_in_place_yaw_threshold
        self.last_effective_yaw_rate = float(self.position_command.yaw_rate)
        self._enter(AresState.POSITION)

    def set_position_command(self, command: PositionControlCommand) -> None:
        self.position_command = command

    def enter_damping_mode(self) -> None:
        self.damping_hold_pos = self.sim.get_state()["joint_pos"].copy()
        self._enter(AresState.DAMPING)

    def _set_damping_hold_command(self) -> None:
        kp = np.full(self.sim.dof_num, self.config.damping_kp, dtype=np.float32)
        kd = np.full(self.sim.dof_num, self.config.damping_kd, dtype=np.float32)
        dq_des = np.zeros(self.sim.dof_num, dtype=np.float32)
        self.sim.set_mit_command(kp=kp, q_des=self.damping_hold_pos, kd=kd, dq_des=dq_des)

    def enter_rl_mode(self, command: np.ndarray | None = None) -> None:
        self.rl_command = np.zeros(3, dtype=np.float32) if command is None else np.asarray(command, dtype=np.float32).reshape(3)
        if self.rl_controller is None:
            self.rl_controller = RLController(self.config.rl, joint_ranges=self._joint_ranges())
        self.rl_controller.reset()
        self.last_rl_target = STAND_POSE.copy()
        self._enter(AresState.RL)

    def set_rl_command(self, command: np.ndarray) -> None:
        self.rl_command = np.asarray(command, dtype=np.float32).reshape(3)

    def crouch(self) -> None:
        self.transition_start_pos = self.sim.get_state()["joint_pos"].copy()
        self.commanded_pos = self.transition_start_pos.copy()
        self._enter(AresState.CROUCHING)

    def request_crouch(self) -> None:
        self.crouch()

    @staticmethod
    def _transition_alpha(elapsed: float, duration: float) -> float:
        if duration <= 0.0:
            return 1.0
        x = float(np.clip(elapsed / duration, 0.0, 1.0))
        return x * x * (3.0 - 2.0 * x)

    def _stabilized_position_command(self, sim_state: dict[str, np.ndarray | float]) -> PositionControlCommand:
        raw = self.position_command
        current_yaw = float(np.asarray(sim_state["base_rpy"], dtype=np.float32)[2])
        yaw_delta = self._wrap_angle(current_yaw - self.position_last_wrapped_yaw)
        self.position_unwrapped_yaw += yaw_delta
        self.position_last_wrapped_yaw = current_yaw

        yaw_command_active = abs(float(raw.yaw_rate)) > self.config.position.turn_in_place_yaw_threshold
        if yaw_command_active:
            self.position_heading_target += raw.yaw_rate * self.config.position.dt
        elif self.position_yaw_command_active:
            self.position_heading_target = self.position_unwrapped_yaw
        self.position_yaw_command_active = yaw_command_active

        yaw_error = self.position_heading_target - self.position_unwrapped_yaw
        effective_yaw_rate = raw.yaw_rate + self.config.position.yaw_feedback_gain * yaw_error
        effective_yaw_rate = float(
            np.clip(
                effective_yaw_rate,
                -self.config.position.max_yaw_rate,
                self.config.position.max_yaw_rate,
            )
        )
        self.last_effective_yaw_rate = effective_yaw_rate
        return PositionControlCommand(
            horizontal_velocity=raw.horizontal_velocity.copy(),
            yaw_rate=effective_yaw_rate,
            height=raw.height,
        )

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        return float((angle + np.pi) % (2.0 * np.pi) - np.pi)

    def _joint_ranges(self) -> np.ndarray | None:
        try:
            import mujoco
        except ModuleNotFoundError:
            return None
        try:
            joint_ids = [mujoco.mj_name2id(self.sim.model, mujoco.mjtObj.mjOBJ_JOINT, name) for name in JOINT_ORDER]
            return self.sim.model.jnt_range[joint_ids].astype(np.float32)
        except Exception:
            return None
