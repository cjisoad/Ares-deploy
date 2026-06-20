from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from control.config import PositionControlCommand
from control.teleop import KEY_A, KEY_D, KEY_E, KEY_Q, KEY_SPACE, KEY_W, KEY_X, VelocityTeleop
from examples.state_machine_demo import parse_stdin_command, position_command, print_prompt, print_target_velocity, rl_command
from robot_io.rs02.backend import RS02HardwareBackend, build_channels, build_mappings
from robot_io.rs02.config import load_rs02_config, require_live_rl_imu
from robot_io.rs02.controller import read_mechanical_positions
from sim.ares_constants import CROUCH_POSE, STAND_POSE
from sim.ares_state_machine import AresState, AresStateMachine, AresStateMachineConfig


DEFAULT_CONFIG_PATH = ROOT / "config" / "rs02_hardware.yaml"
TELEOP_KEYS = {
    "w": KEY_W,
    "x": KEY_X,
    "a": KEY_A,
    "d": KEY_D,
    "q": KEY_Q,
    "e": KEY_E,
    "space": KEY_SPACE,
}


def stdin_worker(commands: queue.Queue[str]) -> None:
    while True:
        line = sys.stdin.readline()
        if not line:
            return
        command = parse_stdin_command(line)
        if command:
            commands.put(command)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Ares state machine on live RS02 CANHub hardware")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--duration", type=float, default=0.0, help="Seconds to run; 0 means forever.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="read current mechanical positions and print expected mappings; no enable, homing, or motion commands",
    )
    parser.add_argument("--live", action="store_true", help="required to send commands to real motors")
    parser.add_argument("--i-understand-live-rs02", action="store_true", help="required together with --live")
    parser.add_argument("--kp", type=float, default=None)
    parser.add_argument("--kd", type=float, default=None)
    parser.add_argument("--damping-kp", type=float, default=None)
    parser.add_argument("--damping-kd", type=float, default=None)
    parser.add_argument("--position-kp", type=float, default=None)
    parser.add_argument("--position-kd", type=float, default=None)
    parser.add_argument("--stand-duration", type=float, default=None)
    parser.add_argument("--crouch-duration", type=float, default=None)
    return parser.parse_args()


def build_readonly_report(config: dict, positions: dict[tuple[str, int], float]) -> str:
    mappings = build_mappings(config)
    channels = build_channels(config)
    interface_by_motor_id = {
        int(motor_id) & 0xFF: channel.interface
        for channel in channels
        for motor_id in channel.motor_ids
    }
    lines = [
        "READ-ONLY RS02 CANHub dry-run",
        "No motors were enabled. No homing or MIT motion-control frames were sent.",
        "Columns: joint, can:id, motor_now, joint_now, crouch_motor, stand_motor, sign, zero_offset",
    ]
    for index, mapping in enumerate(mappings):
        interface = interface_by_motor_id.get(mapping.motor_id, "?")
        key = (interface, mapping.motor_id)
        motor_now = positions.get(key)
        crouch_motor = mapping.joint_to_motor_angle(float(CROUCH_POSE[index]))
        stand_motor = mapping.joint_to_motor_angle(float(STAND_POSE[index]))
        if motor_now is None:
            lines.append(
                f"{mapping.joint_name:24s} {interface}:0x{mapping.motor_id:02X} "
                f"MISSING {interface}:0x{mapping.motor_id:02X} "
                f"crouch_motor={crouch_motor:+.4f} stand_motor={stand_motor:+.4f} "
                f"sign={mapping.sign:+.1f} zero_offset={mapping.zero_offset:+.4f}"
            )
            continue
        joint_now = mapping.motor_to_joint_angle(motor_now)
        crouch_error = motor_now - crouch_motor
        stand_delta = stand_motor - motor_now
        lines.append(
            f"{mapping.joint_name:24s} {interface}:0x{mapping.motor_id:02X} "
            f"motor_now={motor_now:+.4f} joint_now={joint_now:+.4f} "
            f"crouch_motor={crouch_motor:+.4f} crouch_error={crouch_error:+.4f} "
            f"stand_motor={stand_motor:+.4f} stand_delta={stand_delta:+.4f} "
            f"sign={mapping.sign:+.1f} zero_offset={mapping.zero_offset:+.4f}"
        )
    return "\n".join(lines)


def resolve_state_machine_config(config: dict, args: argparse.Namespace) -> AresStateMachineConfig:
    interface = config.get("interface", {})
    state_machine = config.get("state_machine", {})
    resolved = AresStateMachineConfig(
        kp=float(state_machine.get("kp", 45.0) if args.kp is None else args.kp),
        kd=float(state_machine.get("kd", 2.0) if args.kd is None else args.kd),
        damping_kp=float(state_machine.get("damping_kp", 25.0) if args.damping_kp is None else args.damping_kp),
        damping_kd=float(state_machine.get("damping_kd", 3.0) if args.damping_kd is None else args.damping_kd),
        stand_duration=float(state_machine.get("stand_duration", 3.0) if args.stand_duration is None else args.stand_duration),
        crouch_duration=float(
            state_machine.get("crouch_duration", 3.0) if args.crouch_duration is None else args.crouch_duration
        ),
    )
    resolved.position.kp = float(state_machine.get("position_kp", 30.0) if args.position_kp is None else args.position_kp)
    resolved.position.kd = float(state_machine.get("position_kd", 1.5) if args.position_kd is None else args.position_kd)
    rate_hz = float(interface.get("rate_hz", 100.0))
    if rate_hz <= 0.0:
        raise ValueError("interface.rate_hz must be positive")
    resolved.position.dt = 1.0 / rate_hz
    return resolved


def resolve_live_loop_period(backend: RS02HardwareBackend) -> float:
    return float(backend.dt)


def build_startup_parameter_report(config: dict, args: argparse.Namespace, state_machine_config: AresStateMachineConfig) -> str:
    interface = config.get("interface", {})
    safety = config.get("safety", {})
    zeroing = config.get("zeroing", {})
    rl = config.get("rl", {})
    mappings = build_mappings(config)
    channels = build_channels(config)
    interface_by_motor_id = {
        int(motor_id) & 0xFF: channel.interface
        for channel in channels
        for motor_id in channel.motor_ids
    }

    lines = [
        "RS02 loaded parameters before state-machine execution",
        f"config={args.config}",
        (
            "interface: "
            f"rate_hz={float(interface.get('rate_hz', 100.0)):.1f} "
            f"bitrate={int(interface.get('bitrate', 1_000_000))} "
            f"auto_configure={bool(interface.get('auto_configure', True))}"
        ),
        (
            "safety: "
            f"feedback_timeout={float(safety.get('feedback_timeout', 0.25)):.3f}s "
            f"command_timeout={float(safety.get('command_timeout', 0.25)):.3f}s "
            f"default_damping_kd={float(safety.get('default_damping_kd', 0.2)):.3f}"
        ),
        (
            "zeroing: "
            f"enabled={bool(zeroing.get('enabled', True))} "
            f"kp={float(zeroing.get('kp', 18.0)):.3f} "
            f"kd={float(zeroing.get('kd', 0.8)):.3f} "
            f"control_hz={float(zeroing.get('control_hz', 20.0)):.1f} "
            f"max_velocity={float(zeroing.get('max_velocity', zeroing.get('max_velocity_rad_s', 0.5))):.3f} "
            f"max_acceleration={float(zeroing.get('max_acceleration', zeroing.get('max_acceleration_rad_s2', 1.0))):.3f} "
            f"target_tolerance={float(zeroing.get('target_tolerance', 0.03)):.4f} "
            f"settle_count={int(zeroing.get('settle_count', 5))}"
        ),
        (
            "state_machine: "
            "initial_state=initial "
            f"hold_kp={state_machine_config.kp:.3f} hold_kd={state_machine_config.kd:.3f} "
            f"damping_kp={state_machine_config.damping_kp:.3f} damping_kd={state_machine_config.damping_kd:.3f} "
            f"position_kp={state_machine_config.position.kp:.3f} position_kd={state_machine_config.position.kd:.3f} "
            f"stand_duration={state_machine_config.stand_duration:.3f} "
            f"crouch_duration={state_machine_config.crouch_duration:.3f}"
        ),
        (
            "rl: "
            f"allow_live={bool(rl.get('allow_live', False))} "
            f"imu_source={rl.get('imu_source')}"
        ),
        "joints: joint can:id enabled sign zero_offset joint_min joint_max motor_min motor_max",
    ]
    for mapping in mappings:
        interface_name = interface_by_motor_id.get(mapping.motor_id, "?")
        lines.append(
            f"  {mapping.joint_name:24s} {interface_name}:0x{mapping.motor_id:02X} "
            f"enabled={mapping.enabled} sign={mapping.sign:+.1f} "
            f"zero_offset={mapping.zero_offset:+.4f} "
            f"joint_min={mapping.joint_min:+.4f} joint_max={mapping.joint_max:+.4f} "
            f"motor_min={mapping.motor_min} motor_max={mapping.motor_max}"
        )
    lines.append("handoff: joint crouch clamped motor_angle hold_kp hold_kd status")
    for index, mapping in enumerate(mappings):
        crouch = float(CROUCH_POSE[index])
        clamped = mapping.clamp_joint_angle(crouch)
        motor_angle = mapping.joint_to_motor_angle(clamped)
        status = "LIMIT_CLAMP" if abs(clamped - crouch) > 1.0e-6 else "OK"
        lines.append(
            f"  {mapping.joint_name:24s} "
            f"crouch={crouch:+.4f} clamped={clamped:+.4f} "
            f"motor_angle={motor_angle:+.4f} "
            f"hold_kp={state_machine_config.kp:.3f} hold_kd={state_machine_config.kd:.3f} "
            f"{status}"
        )
    return "\n".join(lines)


def run_readonly_dry_run(config: dict) -> None:
    interface = config.get("interface", {})
    channels = build_channels(config)
    positions = read_mechanical_positions(
        channels,
        master_id=int(interface.get("master_id", 0xFD)),
        settle_timeout=float(config.get("zeroing", {}).get("feedback_timeout", 0.5)),
    )
    print(build_readonly_report(config, positions))


def main() -> None:
    args = parse_args()
    hardware_config = load_rs02_config(args.config)
    if args.dry_run:
        run_readonly_dry_run(hardware_config)
        return
    if not args.live or not args.i_understand_live_rs02:
        raise RuntimeError("Live RS02 state machine requires --live --i-understand-live-rs02")

    backend = RS02HardwareBackend(hardware_config, live=True)
    config = resolve_state_machine_config(hardware_config, args)

    teleop = VelocityTeleop()
    commands: queue.Queue[str] = queue.Queue()
    thread = threading.Thread(target=stdin_worker, args=(commands,), daemon=True)
    thread.start()

    print(build_startup_parameter_report(hardware_config, args, config))
    backend.start()
    try:
        state_machine = AresStateMachine(backend, config, initial_state=AresState.INITIAL)
        loop_period = resolve_live_loop_period(backend)
        start = time.monotonic()
        last_state = state_machine.state
        pending_position = False
        pending_rl = False
        print("RS02 CANHub live backend started. Homing completed; crouch hold is active.")
        print_prompt()

        while backend.is_running() and (args.duration <= 0.0 or time.monotonic() - start < args.duration):
            while not commands.empty():
                command = commands.get_nowait()
                if command in ("quit", "exit"):
                    return
                if command in TELEOP_KEYS:
                    teleop.handle_key(TELEOP_KEYS[command])
                    print_target_velocity(teleop, f"teleop {command}")
                    continue
                if command in ("clear", "0"):
                    teleop.set_zero()
                    print_target_velocity(teleop, "teleop clear")
                    continue
                if command == "s":
                    if state_machine.request_stand():
                        pending_position = False
                        pending_rl = False
                        teleop.set_zero()
                        print("-> s")
                    else:
                        print("当前不能进入 s。")
                elif command in ("m", "damping"):
                    if state_machine.request_damping():
                        pending_position = False
                        pending_rl = False
                        teleop.set_zero()
                        print("-> damping")
                    else:
                        print("当前不能进入 damping。")
                elif command == "p":
                    if state_machine.request_position(position_command(state_machine)):
                        pending_rl = False
                        print("-> p")
                    elif state_machine.state in (AresState.INITIAL, AresState.CROUCH):
                        if state_machine.request_stand():
                            pending_position = True
                            pending_rl = False
                            print("-> s -> p")
                    else:
                        print("p 需要先进入 s。")
                elif command == "r":
                    try:
                        require_live_rl_imu(hardware_config)
                    except RuntimeError as exc:
                        print(f"RL 真机默认禁止：{exc}")
                        continue
                    if state_machine.request_rl(rl_command(teleop)):
                        pending_position = False
                        print("-> r")
                    elif state_machine.state in (AresState.INITIAL, AresState.CROUCH):
                        if state_machine.request_stand():
                            pending_position = False
                            pending_rl = True
                            print("-> s -> r")
                    else:
                        print("r 需要先进入 s。")
                elif command == "c":
                    state_machine.request_crouch()
                    pending_position = False
                    pending_rl = False
                    teleop.set_zero()
                    print("-> c")
                else:
                    print("请输入 s、m/damping、p、r、c、quit，或 p/r 状态下的 w/x/a/d/q/e/space。")

            if pending_position and state_machine.state == AresState.STAND:
                state_machine.request_position(position_command(state_machine))
                pending_position = False
                print("-> p")
            if pending_rl and state_machine.state == AresState.STAND:
                require_live_rl_imu(hardware_config)
                state_machine.request_rl(rl_command(teleop))
                pending_rl = False
                print("-> r")

            if state_machine.state == AresState.POSITION:
                teleop_cmd = teleop.get_command()
                state_machine.set_position_command(
                    PositionControlCommand(
                        horizontal_velocity=teleop_cmd.horizontal_velocity,
                        yaw_rate=teleop_cmd.yaw_rate,
                        height=float(state_machine.position_controller.default_stance[2].mean()),
                    )
                )
            elif state_machine.state == AresState.RL:
                state_machine.set_rl_command(rl_command(teleop))

            state_machine.step()
            if state_machine.state != last_state:
                last_state = state_machine.state
                print(f"状态：{last_state.value}")
            time.sleep(loop_period)
    finally:
        backend.stop()


if __name__ == "__main__":
    main()
