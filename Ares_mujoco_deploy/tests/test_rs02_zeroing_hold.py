from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from robot_io.rs02.zero_all_legs import DryRunRobot, ZeroConfig, ZeroTarget, drive_all_to_zero


def test_zeroing_completion_leaves_position_hold_command_active() -> None:
    target = ZeroTarget(leg_name="lf", interface="can_lf", motor_id=0x01, target_angle=0.0)
    robot = DryRunRobot({("can_lf", 0x01): 0.04})
    robot.start()
    config = ZeroConfig(
        control_hz=20.0,
        status_hz=0.0,
        max_velocity_rad_s=0.5,
        max_acceleration_rad_s2=1.0,
        kp=18.0,
        kd=0.8,
        target_tolerance=0.05,
        velocity_tolerance=0.5,
        feedback_timeout=0.5,
        stall_timeout=3.0,
        post_zero_damping_s=3.0,
        settle_count=1,
    )

    result = drive_all_to_zero(robot, (target,), config, print_fn=lambda *_args, **_kwargs: None, sleep_fn=lambda _dt: None)

    assert result.ok
    command = robot.snapshot_commands()[("can_lf", 0x01)]
    assert command.angle == pytest.approx(0.0, abs=config.target_tolerance)
    assert command.kp == pytest.approx(config.kp)
    assert command.kd == pytest.approx(config.kd)


def test_zeroing_completion_keeps_continuous_wrapped_hold_angle() -> None:
    target = ZeroTarget(leg_name="lf", interface="can_lf", motor_id=0x01, target_angle=0.0)
    robot = DryRunRobot({("can_lf", 0x01): 2.0 * np.pi - 0.01})
    robot.start()
    config = ZeroConfig(
        control_hz=20.0,
        status_hz=0.0,
        max_velocity_rad_s=0.5,
        max_acceleration_rad_s2=1.0,
        kp=4.0,
        kd=0.3,
        target_tolerance=0.03,
        velocity_tolerance=0.5,
        feedback_timeout=0.5,
        stall_timeout=3.0,
        post_zero_damping_s=3.0,
        settle_count=1,
    )

    result = drive_all_to_zero(robot, (target,), config, print_fn=lambda *_args, **_kwargs: None, sleep_fn=lambda _dt: None)

    assert result.ok
    command = robot.snapshot_commands()[("can_lf", 0x01)]
    assert command.angle == pytest.approx(2.0 * np.pi, abs=config.target_tolerance)
    assert command.kp == pytest.approx(config.kp)
    assert command.kd == pytest.approx(config.kd)
