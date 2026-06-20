"""Safe zeroing planning primitives for all RS02 leg motors."""

from __future__ import annotations

import argparse
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

from robot_io.rs02.controller import (
    DEFAULT_CHANNELS,
    ChannelConfig,
    RS02CanHubController,
    TimedFeedback,
    discover_leg_channels,
    read_mechanical_positions,
)
from robot_io.rs02.protocol import MitCommand, MotorFeedback


MotorKey = tuple[str, int]
TAU = 2.0 * math.pi
DEFAULT_CONFIG_PATH = Path(__file__).with_name("zero_all_legs.yaml")
YAML_CONFIG_KEYS = {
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
CLI_CONFIG_FIELDS = {
    "control_hz": "control_hz",
    "status_hz": "status_hz",
    "max_velocity": "max_velocity_rad_s",
    "max_acceleration": "max_acceleration_rad_s2",
    "kp": "kp",
    "kd": "kd",
    "target_tolerance": "target_tolerance",
    "velocity_tolerance": "velocity_tolerance",
    "feedback_timeout": "feedback_timeout",
    "stall_timeout": "stall_timeout",
    "post_zero_damping": "post_zero_damping_s",
    "settle_count": "settle_count",
}


@dataclass(frozen=True)
class ZeroTarget:
    leg_name: str
    interface: str
    motor_id: int
    target_angle: float = 0.0


@dataclass(frozen=True)
class ZeroConfig:
    control_hz: float = 20.0
    status_hz: float = 2.0
    max_velocity_rad_s: float = 0.5
    max_acceleration_rad_s2: float = 1.0
    kp: float = 18.0
    kd: float = 0.8
    target_tolerance: float = 0.03
    velocity_tolerance: float = 0.10
    feedback_timeout: float = 0.5
    stall_timeout: float = 3.0
    post_zero_damping_s: float = 3.0
    settle_count: int = 5
    progress_epsilon: float = 0.005

    def __post_init__(self) -> None:
        for name in (
            "control_hz",
            "status_hz",
            "max_velocity_rad_s",
            "max_acceleration_rad_s2",
            "kp",
            "kd",
            "target_tolerance",
            "velocity_tolerance",
            "feedback_timeout",
            "stall_timeout",
            "post_zero_damping_s",
            "settle_count",
            "progress_epsilon",
        ):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be finite")
        if self.control_hz <= 0.0:
            raise ValueError("control_hz must be positive")
        if self.status_hz < 0.0:
            raise ValueError("status_hz must be non-negative")
        if not 0.0 < self.max_velocity_rad_s < 1.0:
            raise ValueError("max_velocity_rad_s must be > 0 and < 1.0")
        if self.max_acceleration_rad_s2 <= 0.0:
            raise ValueError("max_acceleration_rad_s2 must be positive")
        if self.kp < 0.0:
            raise ValueError("kp must be non-negative")
        if self.kd < 0.0:
            raise ValueError("kd must be non-negative")
        if self.target_tolerance <= 0.0:
            raise ValueError("target_tolerance must be positive")
        if self.velocity_tolerance < 0.0:
            raise ValueError("velocity_tolerance must be non-negative")
        if self.feedback_timeout <= 0.0:
            raise ValueError("feedback_timeout must be positive")
        if self.stall_timeout <= 0.0:
            raise ValueError("stall_timeout must be positive")
        if self.post_zero_damping_s < 0.0:
            raise ValueError("post_zero_damping_s must be non-negative")
        if not isinstance(self.settle_count, int) or self.settle_count <= 0:
            raise ValueError("settle_count must be a positive integer")
        if self.progress_epsilon <= 0.0:
            raise ValueError("progress_epsilon must be positive")


@dataclass(frozen=True)
class ZeroRunResult:
    ok: bool
    reason: str
    completed: int
    total: int


@dataclass
class MotorState:
    planned_angle: float
    planned_velocity: float
    settled_count: int
    last_feedback_angle: float
    last_feedback_error: float
    last_feedback_time: float
    last_feedback_sequence: int
    last_progress_time: float
    last_progress_error: float | None = None


class DryRunRobot:
    def __init__(self, initial_angles: dict[MotorKey, float]) -> None:
        now = time.monotonic()
        self._running = False
        self._sequence = 0
        self._feedbacks: dict[MotorKey, TimedFeedback] = {}
        self._commands: dict[MotorKey, MitCommand] = {}
        for (interface, motor_id), angle in initial_angles.items():
            motor_id = int(motor_id)
            if not 0 <= motor_id <= 0xFF:
                raise ValueError(f"Motor ID out of range: 0x{motor_id:X}")
            key = (str(interface), motor_id)
            self._feedbacks[key] = TimedFeedback(
                feedback=MotorFeedback(
                    angle=float(angle),
                    speed=0.0,
                    torque=0.0,
                    temperature_c=0.0,
                    error_code=0,
                    mode_state=0,
                ),
                updated_at=now,
                sequence=0,
            )
            self._commands[key] = MitCommand(
                angle=float(angle),
                speed=0.0,
                torque=0.0,
                kp=0.0,
                kd=0.0,
            )

    def start(self) -> None:
        self._running = True
        print("DRY-RUN: simulation active; no enable or motion-control frames will be sent.")

    def stop(self) -> None:
        self._running = False
        print("DRY-RUN: stopped.")

    def set_motor(self, interface: str, motor_id: int, **kwargs: float) -> MitCommand:
        key = (str(interface), int(motor_id) & 0xFF)
        if key not in self._commands:
            raise ValueError(f"Unknown motor: {key[0]} id={key[1]}")

        command = self._commands[key].replace(**kwargs)
        self._commands[key] = command
        self._sequence += 1
        self._feedbacks[key] = TimedFeedback(
            feedback=MotorFeedback(
                angle=command.angle,
                speed=command.speed,
                torque=command.torque,
                temperature_c=0.0,
                error_code=0,
                mode_state=0,
            ),
            updated_at=time.monotonic(),
            sequence=self._sequence,
        )
        return command

    def set_many(self, commands: dict[MotorKey, dict[str, float]]) -> dict[MotorKey, MitCommand]:
        updated: dict[MotorKey, MitCommand] = {}
        for (interface, motor_id), kwargs in commands.items():
            key = (str(interface), int(motor_id) & 0xFF)
            updated[key] = self.set_motor(interface, motor_id, **kwargs)
        return updated

    def set_all(self, **kwargs: float) -> dict[MotorKey, MitCommand]:
        updated: dict[MotorKey, MitCommand] = {}
        for interface, motor_id in tuple(self._commands):
            updated[(interface, motor_id)] = self.set_motor(interface, motor_id, **kwargs)
        return updated

    def snapshot_feedback(self) -> dict[MotorKey, TimedFeedback]:
        return dict(self._feedbacks)

    def snapshot_commands(self) -> dict[MotorKey, MitCommand]:
        return dict(self._commands)


def wrap_angle_near(angle: float, reference: float = 0.0) -> float:
    if not math.isfinite(angle):
        raise ValueError("angle must be finite")
    if not math.isfinite(reference):
        raise ValueError("reference must be finite")
    return reference + math.remainder(angle - reference, TAU)


def shortest_angle_error(current_angle: float, target_angle: float) -> float:
    return wrap_angle_near(target_angle, current_angle) - current_angle


def build_zero_targets(channels: Iterable[ChannelConfig] = DEFAULT_CHANNELS) -> tuple[ZeroTarget, ...]:
    return tuple(
        ZeroTarget(
            leg_name=channel.name,
            interface=channel.interface,
            motor_id=int(motor_id) & 0xFF,
        )
        for channel in channels
        for motor_id in channel.motor_ids
    )


def format_channel_mapping(channels: Iterable[ChannelConfig]) -> str:
    parts = []
    abbreviations = {
        "Left Front": "LF",
        "Right Front": "RF",
        "Left Rear": "LR",
        "Right Rear": "RR",
    }
    for channel in channels:
        ids = f"0x{channel.motor_ids[0]:02X}-0x{channel.motor_ids[-1]:02X}"
        parts.append(f"{abbreviations.get(channel.name, channel.name)}={channel.interface} {ids}")
    return ", ".join(parts)


def parse_initial_angle_assignments(
    assignments: list[str],
    targets: Iterable[ZeroTarget],
) -> dict[MotorKey, float]:
    expected_format = "canX:0xNN=value"
    allowed = {(target.interface, target.motor_id) for target in targets}
    result = {key: 0.0 for key in allowed}
    for raw in assignments:
        if raw.count("=") != 1:
            raise ValueError(f"Expected --initial-angle format {expected_format}: {raw}")
        address, value_text = raw.split("=", 1)
        if address.count(":") != 1:
            raise ValueError(f"Expected --initial-angle format {expected_format}: {raw}")
        interface, motor_text = address.split(":", 1)
        try:
            motor_id = int(motor_text, 0)
            angle = float(value_text)
        except ValueError as exc:
            raise ValueError(f"Expected --initial-angle format {expected_format}: {raw}") from exc
        if not 0 <= motor_id <= 0xFF:
            raise ValueError(f"Motor ID out of range in --initial-angle: {raw}")
        if not math.isfinite(angle):
            raise ValueError(f"Initial angle must be finite in --initial-angle: {raw}")
        key = (interface, motor_id)
        if key not in allowed:
            raise ValueError(f"Unknown motor in --initial-angle: {raw}")
        result[key] = angle
    return result


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def load_zero_config_yaml(path: str | Path | None) -> dict[str, float | int]:
    if path is None:
        return {}
    config_path = Path(path)
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as stream:
        loaded = yaml.safe_load(stream)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"YAML config must be a mapping: {config_path}")

    values: dict[str, float | int] = {}
    for raw_key, value in loaded.items():
        key = str(raw_key)
        if key not in YAML_CONFIG_KEYS:
            raise ValueError(f"Unknown YAML config key: {key}")
        if value is None:
            continue
        values[YAML_CONFIG_KEYS[key]] = value
    return values


def format_status_table(
    targets: Iterable[ZeroTarget],
    feedbacks: dict[MotorKey, TimedFeedback],
    states: dict[MotorKey, MotorState],
    elapsed_s: float,
) -> str:
    grouped: dict[tuple[str, str], list[str]] = defaultdict(list)
    for target in targets:
        key = (target.interface, target.motor_id)
        timed = feedbacks[key]
        state = states[key]
        feedback_angle = wrap_angle_near(timed.feedback.angle, target.target_angle)
        error = shortest_angle_error(timed.feedback.angle, target.target_angle)
        status = "moving" if state.settled_count == 0 else f"settling({state.settled_count})"
        grouped[(target.leg_name, target.interface)].append(
            f"  0x{target.motor_id:02X}  angle={feedback_angle:+.3f}  "
            f"planned={state.planned_angle:+.3f}  error={error:+.3f}  "
            f"velocity={state.planned_velocity:+.3f}  status={status}"
        )

    sections: list[str] = []
    for (leg_name, interface), lines in grouped.items():
        sections.append(f"[t={elapsed_s:.1f}s] {leg_name} ({interface})")
        sections.extend(lines)
    return "\n".join(sections)


def wait_for_initial_feedback(
    robot: DryRunRobot,
    targets: tuple[ZeroTarget, ...],
    timeout: float,
    poll_interval: float,
) -> dict[MotorKey, TimedFeedback]:
    if timeout <= 0.0:
        raise ValueError("timeout must be positive")
    if poll_interval <= 0.0:
        raise ValueError("poll_interval must be positive")

    expected = {(target.interface, target.motor_id) for target in targets}
    deadline = time.monotonic() + timeout
    while True:
        snapshot = robot.snapshot_feedback()
        if expected.issubset(snapshot):
            return {key: snapshot[key] for key in expected}
        if time.monotonic() >= deadline:
            missing = sorted(expected - set(snapshot))
            missing_text = ", ".join(f"{interface}:0x{motor_id:02X}" for interface, motor_id in missing)
            raise TimeoutError(f"Initial feedback timeout for {missing_text}")
        time.sleep(poll_interval)


def build_initial_states(
    feedbacks: dict[MotorKey, TimedFeedback],
    targets: tuple[ZeroTarget, ...],
) -> dict[MotorKey, MotorState]:
    now = time.monotonic()
    states: dict[MotorKey, MotorState] = {}
    for target in targets:
        key = (target.interface, target.motor_id)
        timed = feedbacks[key]
        feedback_angle = timed.feedback.angle
        error = abs(shortest_angle_error(feedback_angle, target.target_angle))
        states[key] = MotorState(
            planned_angle=feedback_angle,
            planned_velocity=0.0,
            settled_count=0,
            last_feedback_angle=feedback_angle,
            last_feedback_error=error,
            last_feedback_time=timed.updated_at,
            last_feedback_sequence=timed.sequence,
            last_progress_time=now,
            last_progress_error=error,
        )
    return states


def count_completed_states(states: dict[MotorKey, MotorState], settle_count: int) -> int:
    return sum(1 for state in states.values() if state.settled_count >= settle_count)


def hold_damping_after_zero(
    robot: DryRunRobot | RS02CanHubController,
    targets: tuple[ZeroTarget, ...],
    states: dict[MotorKey, MotorState],
    config: ZeroConfig,
    *,
    sleep_fn=time.sleep,
) -> None:
    if config.post_zero_damping_s <= 0.0:
        return
    commands = {
        (target.interface, target.motor_id): {
            "torque": 0.0,
            "speed": 0.0,
            "angle": states[(target.interface, target.motor_id)].planned_angle,
            "kp": 0.0,
            "kd": config.kd,
        }
        for target in targets
    }
    robot.set_many(commands)
    sleep_fn(config.post_zero_damping_s)


def hold_position_after_zero(
    robot: DryRunRobot | RS02CanHubController,
    targets: tuple[ZeroTarget, ...],
    states: dict[MotorKey, MotorState],
    config: ZeroConfig,
) -> None:
    commands = {
        (target.interface, target.motor_id): {
            "torque": 0.0,
            "speed": 0.0,
            "angle": states[(target.interface, target.motor_id)].planned_angle,
            "kp": config.kp,
            "kd": config.kd,
        }
        for target in targets
    }
    robot.set_many(commands)


def drive_all_to_zero(
    robot: DryRunRobot | RS02CanHubController,
    targets: tuple[ZeroTarget, ...],
    config: ZeroConfig,
    *,
    print_fn=print,
    sleep_fn=time.sleep,
) -> ZeroRunResult:
    if not targets:
        return ZeroRunResult(ok=True, reason="completed", completed=0, total=0)

    feedbacks = wait_for_initial_feedback(
        robot,
        targets,
        timeout=config.feedback_timeout,
        poll_interval=min(0.02, 1.0 / config.control_hz),
    )
    now = time.monotonic()
    for target in targets:
        key = (target.interface, target.motor_id)
        timed = feedbacks[key]
        if now - timed.updated_at > config.feedback_timeout:
            return ZeroRunResult(ok=False, reason="feedback-timeout", completed=0, total=len(targets))
    states = build_initial_states(feedbacks, targets)
    total = len(targets)
    dt = 1.0 / config.control_hz
    status_period = 0.0 if config.status_hz == 0.0 else 1.0 / config.status_hz
    started_at = time.monotonic()
    last_status_at = started_at - status_period

    while True:
        now = time.monotonic()
        snapshot = robot.snapshot_feedback()
        updates: dict[MotorKey, dict[str, float]] = {}
        completed = 0

        for target in targets:
            key = (target.interface, target.motor_id)
            timed = snapshot.get(key)
            if timed is None or now - timed.updated_at > config.feedback_timeout:
                hold_damping_after_zero(robot, targets, states, config, sleep_fn=sleep_fn)
                return ZeroRunResult(
                    ok=False,
                    reason="feedback-timeout",
                    completed=count_completed_states(states, config.settle_count),
                    total=total,
                )

            state = states[key]
            planned_angle, planned_velocity = plan_next_angle(
                current_angle=state.planned_angle,
                current_velocity=state.planned_velocity,
                target=target.target_angle,
                max_velocity=config.max_velocity_rad_s,
                max_acceleration=config.max_acceleration_rad_s2,
                dt=dt,
                tolerance=config.target_tolerance,
                velocity_tolerance=config.velocity_tolerance,
            )
            state.planned_angle = planned_angle
            state.planned_velocity = planned_velocity
            updates[key] = {
                "torque": 0.0,
                "speed": 0.0,
                "angle": planned_angle,
                "kp": config.kp,
                "kd": config.kd,
            }

        robot.set_many(updates)
        sleep_fn(dt)

        now = time.monotonic()
        snapshot = robot.snapshot_feedback()
        if status_period > 0.0 and now - last_status_at >= status_period:
            print_fn(format_status_table(targets, snapshot, states, elapsed_s=now - started_at))
            last_status_at = now

        for target in targets:
            key = (target.interface, target.motor_id)
            timed = snapshot.get(key)
            if timed is None:
                hold_damping_after_zero(robot, targets, states, config, sleep_fn=sleep_fn)
                return ZeroRunResult(
                    ok=False,
                    reason="feedback-timeout",
                    completed=count_completed_states(states, config.settle_count),
                    total=total,
                )

            state = states[key]
            feedback_angle = timed.feedback.angle

            if timed.sequence != state.last_feedback_sequence:
                error = abs(shortest_angle_error(feedback_angle, target.target_angle))
                last_error = state.last_feedback_error
                state.last_feedback_angle = feedback_angle
                state.last_feedback_error = error
                progress_error = last_error if state.last_progress_error is None else state.last_progress_error
                if error < last_error and error < progress_error:
                    state.last_progress_time = now
                    state.last_progress_error = error
                state.last_feedback_time = timed.updated_at
                state.last_feedback_sequence = timed.sequence

            error = abs(shortest_angle_error(feedback_angle, target.target_angle))
            state.last_feedback_error = error
            if error <= config.target_tolerance and abs(state.planned_velocity) <= config.velocity_tolerance:
                state.settled_count += 1
            else:
                state.settled_count = 0

            if state.settled_count >= config.settle_count:
                completed += 1
                continue

            if (
                abs(shortest_angle_error(state.planned_angle, target.target_angle)) <= config.target_tolerance
                and now - state.last_progress_time > config.stall_timeout
            ):
                hold_damping_after_zero(robot, targets, states, config, sleep_fn=sleep_fn)
                return ZeroRunResult(ok=False, reason="stall", completed=completed, total=total)

        if completed == total:
            hold_position_after_zero(robot, targets, states, config)
            return ZeroRunResult(ok=True, reason="completed", completed=completed, total=total)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Safely drive all 12 RS02 motors to 0 rad.")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG_PATH), help="YAML file with zeroing parameters")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="simulate zeroing; reads current angles unless --initial-angle is provided",
    )
    parser.add_argument("--no-configure", action="store_true", help="skip ip link CAN configuration")
    parser.add_argument("--bitrate", type=int, default=1_000_000, help="CAN bitrate")
    parser.add_argument("--master-id", type=lambda value: int(value, 0), default=0xFD, help="host CAN ID")
    parser.add_argument("--control-hz", type=float, default=None, help="control loop frequency")
    parser.add_argument("--status-hz", type=float, default=None, help="status print frequency, 0 disables")
    parser.add_argument("--max-velocity", type=float, default=None, help="target angle velocity limit in rad/s")
    parser.add_argument("--max-acceleration", type=float, default=None, help="target angle acceleration limit in rad/s^2")
    parser.add_argument("--kp", type=float, default=None, help="MIT position gain during zeroing")
    parser.add_argument("--kd", type=float, default=None, help="MIT damping gain during zeroing")
    parser.add_argument("--target-tolerance", type=float, default=None, help="target angle tolerance in rad")
    parser.add_argument("--velocity-tolerance", type=float, default=None, help="target velocity tolerance in rad/s")
    parser.add_argument("--feedback-timeout", type=float, default=None, help="feedback timeout in seconds")
    parser.add_argument("--stall-timeout", type=float, default=None, help="stall timeout in seconds")
    parser.add_argument("--post-zero-damping", type=float, default=None, help="damping hold time after successful zeroing")
    parser.add_argument("--settle-count", type=int, default=None, help="stable cycles required before done")
    parser.add_argument(
        "--initial-angle",
        action="append",
        default=[],
        help="dry-run initial angle, for example can_lf:0x01=1.2; if omitted, dry-run reads current hardware angles",
    )
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> ZeroConfig:
    values = load_zero_config_yaml(args.config)
    for arg_name, field_name in CLI_CONFIG_FIELDS.items():
        value = getattr(args, arg_name)
        if value is not None:
            values[field_name] = value
    return ZeroConfig(**values)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    channels = DEFAULT_CHANNELS
    targets = build_zero_targets(channels)

    try:
        config = build_config_from_args(args)
        if args.dry_run:
            if args.initial_angle:
                initial_angles = parse_initial_angle_assignments(args.initial_angle, targets)
            else:
                discovered = discover_leg_channels(master_id=args.master_id)
                if len(discovered) == len(DEFAULT_CHANNELS):
                    channels = discovered
                    targets = build_zero_targets(channels)
                else:
                    print("Discovery incomplete; using configured mapping.")
                initial_angles = read_mechanical_positions(channels, master_id=args.master_id)
                missing = sorted(
                    (target.interface, target.motor_id)
                    for target in targets
                    if (target.interface, target.motor_id) not in initial_angles
                )
                if missing:
                    formatted = ", ".join(f"{interface}:0x{motor_id:02X}" for interface, motor_id in missing)
                    raise ValueError(f"Missing mechanical position feedback for dry-run: {formatted}")
            robot: DryRunRobot | RS02CanHubController = DryRunRobot(initial_angles)
        else:
            discovered = discover_leg_channels(master_id=args.master_id)
            if len(discovered) == len(DEFAULT_CHANNELS):
                channels = discovered
                targets = build_zero_targets(channels)
            else:
                print("Discovery incomplete; using configured mapping.")
            robot = RS02CanHubController(
                channels=channels,
                master_id=args.master_id,
                rate_hz=max(config.control_hz, 20.0),
                bitrate=args.bitrate,
                auto_configure=not args.no_configure,
            )
            robot.set_all(torque=0.0, angle=0.0, speed=0.0, kp=0.0, kd=config.kd)
    except ValueError as exc:
        print(f"CLI error: {exc}")
        return 2

    print("Starting safe zero for 12 RS02 motors.")
    if not args.dry_run and channels != DEFAULT_CHANNELS:
        print(f"Discovery mapping: {format_channel_mapping(channels)}")
    print(f"Mapping: {format_channel_mapping(channels)}.")
    print(f"Mode: {'DRY-RUN' if args.dry_run else 'LIVE'}")

    try:
        robot.start()
        result = drive_all_to_zero(robot, targets, config)
        print(f"{result.reason}: completed {result.completed}/{result.total} motors")
        return 0 if result.ok else 1
    except KeyboardInterrupt:
        print("Interrupted by user.")
        return 130
    finally:
        robot.stop()


def plan_next_angle(
    current_angle: float,
    current_velocity: float,
    target: float,
    max_velocity: float,
    max_acceleration: float,
    dt: float,
    tolerance: float,
    velocity_tolerance: float,
) -> tuple[float, float]:
    for name, value in (
        ("current_angle", current_angle),
        ("current_velocity", current_velocity),
        ("target", target),
        ("max_velocity", max_velocity),
        ("max_acceleration", max_acceleration),
        ("dt", dt),
        ("tolerance", tolerance),
        ("velocity_tolerance", velocity_tolerance),
    ):
        if not math.isfinite(float(value)):
            raise ValueError(f"{name} must be finite")
    if max_velocity <= 0.0:
        raise ValueError("max_velocity must be positive")
    if max_acceleration <= 0.0:
        raise ValueError("max_acceleration must be positive")
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    if tolerance <= 0.0:
        raise ValueError("tolerance must be positive")
    if velocity_tolerance < 0.0:
        raise ValueError("velocity_tolerance must be non-negative")
    if abs(current_velocity) > max_velocity + 1e-12:
        raise ValueError("current_velocity must not exceed max_velocity")

    max_delta_v = max_acceleration * dt
    command_target = wrap_angle_near(target, current_angle)
    error = command_target - current_angle
    if (
        abs(error) <= tolerance
        and abs(current_velocity) <= velocity_tolerance
        and abs(current_velocity) <= max_delta_v
    ):
        return command_target, 0.0

    direction = 1.0 if error > 0.0 else -1.0
    braking_distance = current_velocity * current_velocity / (2.0 * max_acceleration)
    desired_velocity = 0.0 if abs(error) <= braking_distance else direction * max_velocity
    next_velocity = current_velocity + clamp(
        desired_velocity - current_velocity,
        -max_delta_v,
        max_delta_v,
    )
    next_velocity = clamp(next_velocity, -max_velocity, max_velocity)
    next_angle = current_angle + next_velocity * dt
    if (
        (command_target - current_angle) * (command_target - next_angle) <= 0.0
        and abs(command_target - next_angle) <= tolerance
        and abs(next_velocity) <= velocity_tolerance
        and abs(next_velocity) <= max_delta_v
        and abs(current_velocity) <= max_delta_v
    ):
        return command_target, 0.0
    return next_angle, next_velocity


if __name__ == "__main__":
    raise SystemExit(main())
