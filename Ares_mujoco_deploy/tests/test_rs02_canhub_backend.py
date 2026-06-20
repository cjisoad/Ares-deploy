from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeModel:
    def __init__(self) -> None:
        self.opt = types.SimpleNamespace(timestep=0.0)


mujoco_stub = types.ModuleType("mujoco")
mujoco_stub.__path__ = []
mujoco_stub.MjModel = types.SimpleNamespace(from_xml_path=lambda _path: FakeModel())
sys.modules.setdefault("mujoco", mujoco_stub)
sys.modules.setdefault("mujoco.viewer", types.SimpleNamespace(launch_passive=lambda *_args, **_kwargs: None))


from robot_io.rs02.backend import RS02HardwareBackend, build_enabled_zero_targets, build_mappings
from robot_io.rs02.config import require_live_rl_imu
from robot_io.rs02.protocol import MotorFeedback, TimedMotorFeedback
from robot_io.types import MitJointCommand
from examples.rs02_state_machine_live import (
    build_readonly_report,
    build_startup_parameter_report,
    resolve_live_loop_period,
    resolve_state_machine_config,
)
from sim.ares_constants import CROUCH_POSE, JOINT_ORDER, STAND_POSE


def _config() -> dict:
    joints = {}
    for index, joint_name in enumerate(JOINT_ORDER):
        joints[joint_name] = {
            "motor_name": joint_name.removesuffix("_joint"),
            "motor_id": index + 1,
            "enabled": True,
            "sign": 1.0,
            "joint_min": -3.14,
            "joint_max": 3.14,
            "motor_min": None,
            "motor_max": None,
        }
    return {
        "interface": {
            "master_id": 0xFD,
            "rate_hz": 100.0,
            "bitrate": 1_000_000,
            "auto_configure": False,
            "channels": {
                "lf": {"interface": "can_lf", "motor_ids": [1, 2, 3]},
                "rf": {"interface": "can_rf", "motor_ids": [4, 5, 6]},
                "lb": {"interface": "can_lr", "motor_ids": [7, 8, 9]},
                "rb": {"interface": "can_rr", "motor_ids": [10, 11, 12]},
            },
        },
        "safety": {
            "startup_timeout": 0.1,
            "feedback_timeout": 0.25,
            "command_timeout": 0.25,
            "default_damping_kd": 0.2,
        },
        "state": {
            "base_height": 0.0,
            "motor_zero_pose": "crouch",
        },
        "zeroing": {
            "enabled": True,
            "control_hz": 50.0,
            "status_hz": 0.0,
            "max_velocity": 0.5,
            "max_acceleration": 1.0,
            "kp": 18.0,
            "kd": 0.8,
            "target_tolerance": 0.03,
            "velocity_tolerance": 0.10,
            "feedback_timeout": 0.5,
            "stall_timeout": 3.0,
            "post_zero_damping": 0.0,
            "settle_count": 2,
            "progress_epsilon": 0.005,
        },
        "state_machine": {
            "kp": 7.0,
            "kd": 0.4,
            "damping_kp": 3.0,
            "damping_kd": 0.3,
            "position_kp": 6.0,
            "position_kd": 0.35,
            "stand_duration": 4.0,
            "crouch_duration": 2.5,
        },
        "rl": {
            "allow_live": False,
            "imu_source": None,
        },
        "dry_run": {
            "tracking_alpha": 1.0,
            "assume_homed": True,
        },
        "joints": joints,
    }


def test_motor_zero_pose_crouch_offsets_joint_motor_conversion() -> None:
    config = _config()
    mappings = build_mappings(config)

    for index, mapping in enumerate(mappings):
        assert mapping.joint_to_motor_angle(float(CROUCH_POSE[index])) == pytest.approx(0.0)
        assert mapping.motor_to_joint_angle(0.0) == pytest.approx(float(CROUCH_POSE[index]))

    joint_target = CROUCH_POSE.copy()
    joint_target[1] += 0.25
    assert mappings[1].joint_to_motor_angle(float(joint_target[1])) == pytest.approx(0.25)


def test_dry_run_backend_starts_in_crouch_after_assumed_homing() -> None:
    backend = RS02HardwareBackend(_config(), live=False)

    backend.start()
    state = backend.get_state()

    np.testing.assert_allclose(state["joint_pos"], CROUCH_POSE, atol=1e-6)


def test_live_rl_requires_explicit_imu_source() -> None:
    config = _config()

    with pytest.raises(RuntimeError, match="IMU"):
        require_live_rl_imu(config)

    config["rl"]["allow_live"] = True
    config["rl"]["imu_source"] = "serial:/dev/ttyIMU0"
    assert require_live_rl_imu(config) == "serial:/dev/ttyIMU0"


def test_live_backend_uses_canhub_controller_and_rejects_old_serial_config() -> None:
    config = _config()
    config["interface"].pop("channels")
    config["interface"]["port"] = "/dev/ttyUSB0"
    config["interface"]["serial_baud"] = 921600

    with pytest.raises(ValueError, match="channels"):
        RS02HardwareBackend(config, live=True)


def test_readonly_report_prints_current_and_expected_motor_angles() -> None:
    config = _config()
    positions = {
        ("can_lf", 0x01): 0.10,
        ("can_lf", 0x02): -0.25,
    }

    report = build_readonly_report(config, positions)

    assert "READ-ONLY RS02 CANHub dry-run" in report
    assert "lf_hip_base_joint" in report
    assert "can_lf:0x01" in report
    assert "motor_now=+0.1000" in report
    assert f"joint_now={CROUCH_POSE[0] + 0.10:+.4f}" in report
    assert "crouch_motor=+0.0000" in report
    assert "stand_motor=-0.0084" in report
    assert "MISSING can_lf:0x03" in report


def test_enabled_zero_targets_only_include_enabled_motors() -> None:
    config = _config()
    for joint in config["joints"].values():
        joint["enabled"] = False
    config["joints"]["lf_hip_base_joint"]["enabled"] = True
    config["joints"]["rf_calf_thigh_joint"]["enabled"] = True

    targets = build_enabled_zero_targets(config)

    assert [(target.interface, target.motor_id) for target in targets] == [
        ("can_lf", 0x01),
        ("can_rf", 0x06),
    ]


def test_state_machine_config_uses_yaml_defaults_and_cli_overrides() -> None:
    config = _config()
    args = types.SimpleNamespace(
        kp=None,
        kd=None,
        damping_kp=None,
        damping_kd=0.9,
        position_kp=None,
        position_kd=0.8,
        stand_duration=None,
        crouch_duration=1.5,
    )

    state_machine_config = resolve_state_machine_config(config, args)

    assert state_machine_config.kp == pytest.approx(7.0)
    assert state_machine_config.kd == pytest.approx(0.4)
    assert state_machine_config.damping_kp == pytest.approx(3.0)
    assert state_machine_config.damping_kd == pytest.approx(0.9)
    assert state_machine_config.position.kp == pytest.approx(6.0)
    assert state_machine_config.position.kd == pytest.approx(0.8)
    assert state_machine_config.stand_duration == pytest.approx(4.0)
    assert state_machine_config.crouch_duration == pytest.approx(1.5)


def test_state_machine_config_uses_live_interface_period_for_position_control() -> None:
    config = _config()
    config["interface"]["rate_hz"] = 100.0

    state_machine_config = resolve_state_machine_config(
        config,
        types.SimpleNamespace(
            kp=None,
            kd=None,
            damping_kp=None,
            damping_kd=None,
            position_kp=None,
            position_kd=None,
            stand_duration=None,
            crouch_duration=None,
        ),
    )

    assert state_machine_config.position.dt == pytest.approx(0.01)
    assert int(state_machine_config.position.step_period / state_machine_config.position.dt) == 34


def test_live_state_machine_loop_uses_backend_period_not_mujoco_period() -> None:
    backend = RS02HardwareBackend(_config(), live=False)

    assert resolve_live_loop_period(backend) == pytest.approx(0.01)


def test_startup_report_prints_crouch_handoff_motor_targets_after_joint_clamp() -> None:
    config = _config()
    config["joints"]["lf_hip_base_joint"]["joint_min"] = float(CROUCH_POSE[0] + 0.2)
    args = types.SimpleNamespace(config="test.yaml")
    state_machine_config = resolve_state_machine_config(
        config,
        types.SimpleNamespace(
            kp=None,
            kd=None,
            damping_kp=None,
            damping_kd=None,
            position_kp=None,
            position_kd=None,
            stand_duration=None,
            crouch_duration=None,
        ),
    )

    report = build_startup_parameter_report(config, args, state_machine_config)

    assert "handoff: joint crouch clamped motor_angle hold_kp hold_kd" in report
    assert "lf_hip_base_joint" in report
    assert f"crouch={CROUCH_POSE[0]:+.4f}" in report
    assert f"clamped={CROUCH_POSE[0] + 0.2:+.4f}" in report
    assert "motor_angle=+0.2000" in report
    assert "LIMIT_CLAMP" in report


def test_backend_wraps_motor_target_near_current_feedback_for_handoff() -> None:
    backend = RS02HardwareBackend(_config(), live=False)
    mapping = backend.mappings[0]
    backend._apply_feedback(
        0,
        mapping,
        TimedMotorFeedback(
            value=MotorFeedback(
                angle=2.0 * np.pi - 0.01,
                speed=0.0,
                torque=0.0,
                temperature_c=0.0,
                error_code=0,
                mode_state=0,
            ),
            updated_at=0.0,
            seq=1,
        ),
    )
    command = types.SimpleNamespace(
        q_des=CROUCH_POSE.copy(),
        dq_des=np.zeros(12, dtype=np.float32),
        tau_ff=np.zeros(12, dtype=np.float32),
        kp=np.full(12, 5.0, dtype=np.float32),
        kd=np.full(12, 0.3, dtype=np.float32),
    )

    motor_command = backend._joint_command_to_motor(mapping, 0, command)

    assert motor_command.angle == pytest.approx(2.0 * np.pi, abs=0.02)
    assert motor_command.kp == pytest.approx(5.0)
    assert motor_command.kd == pytest.approx(0.3)


def test_backend_keeps_raw_motor_angle_reference_when_joint_position_is_reset_to_crouch() -> None:
    backend = RS02HardwareBackend(_config(), live=False)
    mapping = backend.mappings[0]
    backend._apply_feedback(
        0,
        mapping,
        TimedMotorFeedback(
            value=MotorFeedback(
                angle=2.0 * np.pi - 0.01,
                speed=0.0,
                torque=0.0,
                temperature_c=0.0,
                error_code=0,
                mode_state=0,
            ),
            updated_at=0.0,
            seq=1,
        ),
    )
    backend.joint_pos = CROUCH_POSE.copy()
    command = types.SimpleNamespace(
        q_des=CROUCH_POSE.copy(),
        dq_des=np.zeros(12, dtype=np.float32),
        tau_ff=np.zeros(12, dtype=np.float32),
        kp=np.full(12, 5.0, dtype=np.float32),
        kd=np.full(12, 0.3, dtype=np.float32),
    )

    motor_command = backend._joint_command_to_motor(mapping, 0, command)

    assert motor_command.angle == pytest.approx(2.0 * np.pi, abs=0.02)


def test_live_feedback_wraps_motor_position_to_zero_branch_for_joint_state() -> None:
    config = _config()
    config["joints"]["lf_hip_base_joint"]["sign"] = -1.0
    backend = RS02HardwareBackend(config, live=False)
    mapping = backend.mappings[0]

    backend._apply_feedback(
        0,
        mapping,
        TimedMotorFeedback(
            value=MotorFeedback(
                angle=2.0 * np.pi + 0.005,
                speed=0.0,
                torque=0.0,
                temperature_c=0.0,
                error_code=0,
                mode_state=0,
            ),
            updated_at=0.0,
            seq=1,
        ),
    )

    assert backend.motor_pos[0] == pytest.approx(2.0 * np.pi + 0.005)
    assert backend.joint_pos[0] == pytest.approx(float(CROUCH_POSE[0]) - 0.005)


def test_logged_lf_hip_feedback_does_not_create_dangerous_stand_command() -> None:
    config = _config()
    config["joints"]["lf_hip_base_joint"]["sign"] = -1.0
    config["joints"]["lf_hip_base_joint"]["joint_min"] = -0.5
    backend = RS02HardwareBackend(config, live=False)
    mapping = backend.mappings[0]
    logged_motor_angle = 6.839990

    backend._apply_feedback(
        0,
        mapping,
        TimedMotorFeedback(
            value=MotorFeedback(
                angle=logged_motor_angle,
                speed=0.0,
                torque=0.0,
                temperature_c=27.0,
                error_code=0,
                mode_state=2,
            ),
            updated_at=0.0,
            seq=1,
        ),
    )
    transition_start = CROUCH_POSE.copy()
    transition_start[0] = backend.joint_pos[0]
    command = MitJointCommand.from_arrays(
        backend.dof_num,
        kp=np.full(backend.dof_num, 3.0, dtype=np.float32),
        q_des=transition_start,
        kd=np.full(backend.dof_num, 0.3, dtype=np.float32),
    )

    motor_command = backend._joint_command_to_motor(mapping, 0, command)

    assert motor_command.angle == pytest.approx(logged_motor_angle, abs=1.0e-4)
    assert motor_command.angle < 6.85
