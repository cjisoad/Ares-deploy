from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

class StubPositionController:
    def __init__(self, _model, _config) -> None:
        self.default_stance = np.zeros((3, 4), dtype=np.float32)

    def reset(self, _joint_pos: np.ndarray) -> None:
        return None


from sim.ares_constants import CROUCH_POSE, STAND_POSE
from sim.ares_state_machine import AresState, AresStateMachine, AresStateMachineConfig


position_controller_stub = types.ModuleType("control.position_controller")
position_controller_stub.PositionController = StubPositionController
sys.modules["control.position_controller"] = position_controller_stub


class FakeRobotBackend:
    def __init__(self, joint_pos: np.ndarray | None = None) -> None:
        self.model = object()
        self.dof_num = 12
        self.step_count = 0
        self.timestamp = 0.0
        self.joint_pos = CROUCH_POSE.copy() if joint_pos is None else np.asarray(joint_pos, dtype=np.float32).copy()
        self.joint_vel = np.zeros(self.dof_num, dtype=np.float32)
        self.kp = np.zeros(self.dof_num, dtype=np.float32)
        self.q_des = self.joint_pos.copy()
        self.kd = np.zeros(self.dof_num, dtype=np.float32)
        self.dq_des = np.zeros(self.dof_num, dtype=np.float32)
        self.tau_ff = np.zeros(self.dof_num, dtype=np.float32)

    def start(self) -> None:
        return None

    def stop(self) -> None:
        return None

    def close(self) -> None:
        return None

    def is_running(self) -> bool:
        return True

    def set_mit_command(
        self,
        kp: np.ndarray,
        q_des: np.ndarray,
        kd: np.ndarray,
        dq_des: np.ndarray | None = None,
        tau_ff: np.ndarray | None = None,
    ) -> None:
        self.kp = np.asarray(kp, dtype=np.float32).reshape(self.dof_num)
        self.q_des = np.asarray(q_des, dtype=np.float32).reshape(self.dof_num)
        self.kd = np.asarray(kd, dtype=np.float32).reshape(self.dof_num)
        self.dq_des = (
            np.zeros(self.dof_num, dtype=np.float32)
            if dq_des is None
            else np.asarray(dq_des, dtype=np.float32).reshape(self.dof_num)
        )
        self.tau_ff = (
            np.zeros(self.dof_num, dtype=np.float32)
            if tau_ff is None
            else np.asarray(tau_ff, dtype=np.float32).reshape(self.dof_num)
        )

    def get_state(self) -> dict[str, np.ndarray | float]:
        return {
            "time": float(self.timestamp),
            "base_pos": np.zeros(3, dtype=np.float32),
            "base_rpy": np.zeros(3, dtype=np.float32),
            "base_omega": np.zeros(3, dtype=np.float32),
            "base_acc": np.zeros(3, dtype=np.float32),
            "joint_pos": self.joint_pos.copy(),
            "joint_vel": self.joint_vel.copy(),
            "joint_tau": np.zeros(self.dof_num, dtype=np.float32),
        }

    def step(self) -> dict[str, np.ndarray | float]:
        self.step_count += 1
        self.timestamp = self.step_count * 0.001
        return self.get_state()


def test_request_damping_enters_mode_and_holds_current_joint_pose() -> None:
    sim = FakeRobotBackend(STAND_POSE + 0.1)
    state_machine = AresStateMachine(
        sim,
        AresStateMachineConfig(damping_kp=6.0, damping_kd=1.2),
    )
    state_machine._enter(AresState.STAND)

    assert state_machine.request_damping()

    state_machine.step()

    assert state_machine.state == AresState.DAMPING
    np.testing.assert_allclose(sim.kp, np.full(12, 6.0, dtype=np.float32))
    np.testing.assert_allclose(sim.kd, np.full(12, 1.2, dtype=np.float32))
    np.testing.assert_allclose(sim.q_des, STAND_POSE + 0.1)
    np.testing.assert_allclose(sim.dq_des, np.zeros(12, dtype=np.float32))


def test_initial_start_holds_crouch_without_zero_torque_gap() -> None:
    sim = FakeRobotBackend(CROUCH_POSE)
    config = AresStateMachineConfig(kp=11.0, kd=0.7)

    state_machine = AresStateMachine(sim, config, initial_state=AresState.INITIAL)

    assert state_machine.state == AresState.INITIAL
    np.testing.assert_allclose(sim.kp, np.full(12, 11.0, dtype=np.float32))
    np.testing.assert_allclose(sim.kd, np.full(12, 0.7, dtype=np.float32))
    np.testing.assert_allclose(sim.q_des, CROUCH_POSE)

    state_machine.step()

    np.testing.assert_allclose(sim.kp, np.full(12, 11.0, dtype=np.float32))
    np.testing.assert_allclose(sim.kd, np.full(12, 0.7, dtype=np.float32))
    np.testing.assert_allclose(sim.q_des, CROUCH_POSE)


def test_damping_target_stays_at_entry_pose_during_drag_motion() -> None:
    sim = FakeRobotBackend(STAND_POSE)
    config = AresStateMachineConfig(
        damping_kp=5.0,
        damping_kd=1.5,
    )
    state_machine = AresStateMachine(sim, config)
    state_machine._enter(AresState.STAND)
    state_machine.request_damping()

    dragged_pose = STAND_POSE.copy()
    dragged_pose[0] += 0.25
    sim.joint_pos = dragged_pose.copy()
    sim.joint_vel[0] = 0.20
    state_machine.step()

    np.testing.assert_allclose(state_machine.damping_hold_pos, STAND_POSE)
    np.testing.assert_allclose(sim.q_des, STAND_POSE)

    sim.joint_vel[:] = 0.0
    sim.step_count += 4
    sim.timestamp = sim.step_count * 0.001
    state_machine.step()

    np.testing.assert_allclose(state_machine.damping_hold_pos, STAND_POSE)
    np.testing.assert_allclose(sim.q_des, STAND_POSE)


def test_damping_does_not_retarget_passive_sag_without_fast_motion() -> None:
    sim = FakeRobotBackend(STAND_POSE)
    state_machine = AresStateMachine(sim)
    state_machine._enter(AresState.STAND)
    state_machine.request_damping()

    sagged_pose = STAND_POSE.copy()
    sagged_pose[0] += 0.08
    sim.joint_pos = sagged_pose
    sim.joint_vel[:] = 0.0
    state_machine.step()

    np.testing.assert_allclose(state_machine.damping_hold_pos, STAND_POSE)
    np.testing.assert_allclose(sim.q_des, STAND_POSE)


def test_stand_request_from_damping_transitions_from_current_pose() -> None:
    sim = FakeRobotBackend(STAND_POSE)
    state_machine = AresStateMachine(sim)
    state_machine._enter(AresState.STAND)
    state_machine.request_damping()

    dragged_pose = STAND_POSE.copy()
    dragged_pose[2] += 0.30
    sim.joint_pos = dragged_pose.copy()

    assert state_machine.request_stand()

    assert state_machine.state == AresState.STANDING
    np.testing.assert_allclose(state_machine.transition_start_pos, dragged_pose)
