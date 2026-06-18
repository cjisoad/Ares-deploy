"""Four-channel RS02 controller for RobStride USB_CANHUB SocketCAN ports."""

from __future__ import annotations

import datetime as dt
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

try:
    import can
except ImportError as exc:  # pragma: no cover - exercised only on missing dependency
    can = None
    CAN_IMPORT_ERROR = exc
else:
    CAN_IMPORT_ERROR = None

from robot_io.rs02.protocol import (
    DEFAULT_MASTER_ID,
    MECH_POS_INDEX,
    CanFrame,
    FeedbackFrame,
    MitCommand,
    MotorFeedback,
    TimedMotorFeedback,
    build_enable_frame,
    build_get_parameter_frame,
    build_motion_control_frame,
    build_set_can_id_frame,
    build_set_mechanical_zero_frame,
    build_set_run_mode_frame,
    build_stop_frame,
    parse_feedback_frame,
    parse_parameter_frame,
)


@dataclass(frozen=True)
class ChannelConfig:
    interface: str
    motor_ids: tuple[int, ...]
    name: str = ""


LEG_CHANNELS = (
    ChannelConfig("can_lf", (0x01, 0x02, 0x03), "Left Front"),
    ChannelConfig("can_rf", (0x04, 0x05, 0x06), "Right Front"),
    ChannelConfig("can_lr", (0x07, 0x08, 0x09), "Left Rear"),
    ChannelConfig("can_rr", (0x0A, 0x0B, 0x0C), "Right Rear"),
)
DEFAULT_CHANNELS = LEG_CHANNELS
LEG_ID_GROUPS: tuple[tuple[str, tuple[int, ...]], ...] = tuple(
    (channel.name, channel.motor_ids) for channel in LEG_CHANNELS
)
DEFAULT_DISCOVERY_INTERFACES = ("can_lf", "can_rf", "can_lr", "can_rr")


@dataclass(frozen=True)
class TimedFeedback:
    feedback: MotorFeedback
    updated_at: float
    sequence: int


@dataclass(frozen=True)
class TimedParameter:
    index: int
    value: float | int
    updated_at: float
    sequence: int


@dataclass(frozen=True)
class MotorConfig:
    name: str
    motor_id: int
    enabled: bool
    default_command: MitCommand
    angle_min: float | None = None
    angle_max: float | None = None

    def validate_command(self, command: MitCommand) -> MitCommand | None:
        command = command.clamped()
        if self.angle_min is not None and command.angle < self.angle_min:
            return None
        if self.angle_max is not None and command.angle > self.angle_max:
            return None
        return command


class MotorSessionLogger:
    """Append-only TXT logger for live RS02 command and feedback samples."""

    def __init__(
        self,
        log_dir: Path | str | None = None,
        *,
        session_name: str | None = None,
        clock=time.monotonic,
    ) -> None:
        root = Path(__file__).resolve().parents[3]
        self.log_dir = Path(log_dir) if log_dir is not None else root / "logs"
        self.clock = clock
        self._lock = threading.Lock()
        self._file = None
        self._queue: queue.SimpleQueue[str | None] | None = None
        self._thread: threading.Thread | None = None
        self.path: Path | None = None

        timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        suffix = f"_{session_name}" if session_name else ""
        filename = f"rs02_canhub_{timestamp}_{os.getpid()}{suffix}.txt"
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            self.path = self.log_dir / filename
            self._file = self.path.open("w", encoding="utf-8", buffering=1)
            self._file.write("# RS02 CANHub motor log\n")
            self._file.write(f"# created_at={dt.datetime.now().isoformat(timespec='seconds')}\n")
            self._file.write(
                "time_s\tevent\tinterface\tmotor_id\tangle_rad\tspeed_rad_s\ttorque_nm\t"
                "kp\tkd\ttemperature_c\terror_code\tmode_state\n"
            )
            self._queue = queue.SimpleQueue()
            self._thread = threading.Thread(
                target=self._writer_loop,
                args=(self._queue,),
                name="rs02-log-writer",
                daemon=True,
            )
            self._thread.start()
        except OSError:
            self._file = None
            self._queue = None
            self._thread = None
            self.path = None

    def log_command(self, interface: str, motor_id: int, command: MitCommand) -> None:
        self._write(
            (
                f"{self.clock():.6f}",
                "command",
                str(interface),
                f"0x{int(motor_id) & 0xFF:02X}",
                f"{command.angle:.6f}",
                f"{command.speed:.6f}",
                f"{command.torque:.6f}",
                f"{command.kp:.6f}",
                f"{command.kd:.6f}",
                "",
                "",
                "",
            )
        )

    def log_feedback(self, interface: str, motor_id: int, feedback: MotorFeedback) -> None:
        self._write(
            (
                f"{self.clock():.6f}",
                "feedback",
                str(interface),
                f"0x{int(motor_id) & 0xFF:02X}",
                f"{feedback.angle:.6f}",
                f"{feedback.speed:.6f}",
                f"{feedback.torque:.6f}",
                "",
                "",
                f"{feedback.temperature_c:.2f}",
                str(feedback.error_code),
                str(feedback.mode_state),
            )
        )

    def close(self) -> Path | None:
        with self._lock:
            log_queue = self._queue
            thread = self._thread
            self._queue = None
            self._thread = None
        if log_queue is not None:
            log_queue.put(None)
        if thread is not None:
            thread.join(timeout=2.0)
        return self.path

    def _write(self, columns: tuple[str, ...]) -> None:
        with self._lock:
            log_queue = self._queue
            if log_queue is None:
                return
        log_queue.put("\t".join(columns) + "\n")

    def _writer_loop(self, log_queue: queue.SimpleQueue[str | None]) -> None:
        while True:
            row = log_queue.get()
            if row is None:
                break
            if self._file is None:
                continue
            try:
                self._file.write(row)
            except OSError:
                self._file = None
        if self._file is not None:
            try:
                self._file.flush()
                self._file.close()
            except OSError:
                pass
            finally:
                self._file = None


def _send_frame(bus: "can.BusABC", frame: CanFrame, timeout: float = 0.2) -> None:
    assert can is not None
    msg = can.Message(
        arbitration_id=frame.arbitration_id & 0x1FFFFFFF,
        data=frame.data,
        is_extended_id=frame.is_extended_id,
        is_remote_frame=False,
    )
    bus.send(msg, timeout=timeout)


def discover_leg_channels(
    candidate_interfaces: Iterable[str] = DEFAULT_DISCOVERY_INTERFACES,
    master_id: int = DEFAULT_MASTER_ID,
    probe_timeout: float = 0.2,
    settle_timeout: float = 0.5,
) -> tuple[ChannelConfig, ...]:
    """Map leg motor ID groups to current SocketCAN interface names using read-only probes."""
    if can is None:
        raise RuntimeError(f"python-can is not installed: {CAN_IMPORT_ERROR}")

    expected_ids = {motor_id for _, motor_ids in LEG_ID_GROUPS for motor_id in motor_ids}
    buses: dict[str, "can.BusABC"] = {}
    seen: dict[int, str] = {}
    try:
        for interface in candidate_interfaces:
            try:
                buses[str(interface)] = can.Bus(interface="socketcan", channel=str(interface))
            except Exception:
                continue

        for interface, bus in buses.items():
            for motor_id in sorted(expected_ids):
                frame = build_get_parameter_frame(motor_id, master_id, MECH_POS_INDEX)
                try:
                    _send_frame(bus, frame, timeout=probe_timeout)
                except Exception:
                    continue
                time.sleep(0.003)

            deadline = time.monotonic() + settle_timeout
            while time.monotonic() < deadline:
                try:
                    msg = bus.recv(timeout=0.02)
                except Exception:
                    break
                if msg is None:
                    continue
                parsed = parse_parameter_frame(
                    FeedbackFrame(msg.arbitration_id, bytes(msg.data), bool(msg.is_extended_id)),
                    expected_ids,
                )
                if parsed is None:
                    continue
                motor_id, index, _ = parsed
                if index == MECH_POS_INDEX and motor_id not in seen:
                    seen[motor_id] = interface

        discovered: list[ChannelConfig] = []
        for leg_name, motor_ids in LEG_ID_GROUPS:
            interfaces = {seen.get(motor_id) for motor_id in motor_ids}
            if len(interfaces) != 1 or None in interfaces:
                continue
            discovered.append(ChannelConfig(str(next(iter(interfaces))), motor_ids, leg_name))
        return tuple(discovered)
    finally:
        for bus in buses.values():
            try:
                bus.shutdown()
            except Exception:
                pass


def read_mechanical_positions(
    channels: Iterable[ChannelConfig],
    master_id: int = DEFAULT_MASTER_ID,
    probe_timeout: float = 0.2,
    settle_timeout: float = 0.5,
) -> dict[tuple[str, int], float]:
    """Read mechanical position parameters without changing motor state."""
    if can is None:
        raise RuntimeError(f"python-can is not installed: {CAN_IMPORT_ERROR}")

    channels = tuple(channels)
    expected_by_interface = {
        channel.interface: {int(motor_id) & 0xFF for motor_id in channel.motor_ids}
        for channel in channels
    }
    buses: dict[str, "can.BusABC"] = {}
    positions: dict[tuple[str, int], float] = {}
    try:
        for channel in channels:
            buses[channel.interface] = can.Bus(interface="socketcan", channel=channel.interface)

        for channel in channels:
            bus = buses[channel.interface]
            for motor_id in channel.motor_ids:
                frame = build_get_parameter_frame(motor_id, master_id, MECH_POS_INDEX)
                try:
                    _send_frame(bus, frame, timeout=probe_timeout)
                except Exception:
                    continue
                time.sleep(0.003)

        deadline = time.monotonic() + settle_timeout
        while time.monotonic() < deadline:
            for interface, bus in buses.items():
                try:
                    msg = bus.recv(timeout=0.01)
                except Exception:
                    continue
                if msg is None:
                    continue
                parsed = parse_parameter_frame(
                    FeedbackFrame(msg.arbitration_id, bytes(msg.data), bool(msg.is_extended_id)),
                    expected_by_interface[interface],
                )
                if parsed is None:
                    continue
                motor_id, index, value = parsed
                if index == MECH_POS_INDEX:
                    positions[(interface, motor_id)] = float(value)
        return positions
    finally:
        for bus in buses.values():
            try:
                bus.shutdown()
            except Exception:
                pass


class RS02CanHubController:
    def __init__(
        self,
        channels: Iterable[ChannelConfig] = DEFAULT_CHANNELS,
        master_id: int = DEFAULT_MASTER_ID,
        rate_hz: float = 100.0,
        bitrate: int = 1_000_000,
        auto_configure: bool = True,
        motor_configs: dict[int, MotorConfig] | None = None,
        logger: MotorSessionLogger | None = None,
    ) -> None:
        self.channels = tuple(channels)
        if not self.channels:
            raise ValueError("At least one CAN channel is required")

        self.master_id = int(master_id) & 0xFF
        self.rate_hz = max(1.0, min(300.0, float(rate_hz)))
        self.bitrate = int(bitrate)
        self.auto_configure = bool(auto_configure)
        self.motor_configs = motor_configs or {}

        self.commands: dict[tuple[str, int], MitCommand] = {}
        for channel in self.channels:
            for motor_id in channel.motor_ids:
                motor_id = int(motor_id) & 0xFF
                cfg = self.motor_configs.get(motor_id)
                if cfg is not None and not cfg.enabled:
                    continue
                self.commands[(channel.interface, motor_id)] = MitCommand() if cfg is None else cfg.default_command
        if not self.commands:
            raise ValueError("At least one motor is required")
        self.logger = logger if logger is not None else MotorSessionLogger()

        self.feedbacks: dict[tuple[str, int], TimedFeedback] = {}
        self.parameters: dict[tuple[str, int, int], TimedParameter] = {}
        self._buses: dict[str, "can.BusABC"] = {}
        self._rx_threads: list[threading.Thread] = []
        self._control_thread: threading.Thread | None = None
        self._running = threading.Event()
        self._command_lock = threading.Lock()
        self._feedback_lock = threading.Lock()
        self._sequence = 0

    @property
    def running(self) -> threading.Event:
        return self._running

    def start(self) -> None:
        if can is None:
            raise RuntimeError(f"python-can is not installed: {CAN_IMPORT_ERROR}")
        if self._running.is_set():
            return
        if self.auto_configure:
            self.configure_interfaces()
        self._open_buses()
        self._running.set()
        self._start_receivers()
        self._enter_mit_mode()
        self._control_thread = threading.Thread(target=self._control_loop, name="rs02-control", daemon=True)
        self._control_thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        self._running.clear()
        if self._control_thread and self._control_thread.is_alive():
            self._control_thread.join(timeout=timeout)
        self._control_thread = None
        self._send_safe_stop()
        for thread in self._rx_threads:
            if thread.is_alive():
                thread.join(timeout=timeout)
        self._rx_threads.clear()
        for bus in self._buses.values():
            try:
                bus.shutdown()
            except Exception:
                pass
        self._buses.clear()
        if self.logger is not None:
            self.logger.close()

    def configure_interfaces(self) -> None:
        for channel in self.channels:
            subprocess.run(["ip", "link", "set", channel.interface, "down"], check=False)
            try:
                subprocess.run(
                    ["ip", "link", "set", channel.interface, "type", "can", "bitrate", str(self.bitrate)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["ip", "link", "set", channel.interface, "txqueuelen", "1000"],
                    check=False,
                    capture_output=True,
                    text=True,
                )
                subprocess.run(
                    ["ip", "link", "set", channel.interface, "up"],
                    check=True,
                    capture_output=True,
                    text=True,
                )
            except subprocess.CalledProcessError as exc:
                detail = (exc.stderr or exc.stdout or str(exc)).strip()
                raise RuntimeError(
                    f"Failed to configure {channel.interface}. Run as root or configure it manually. "
                    f"Details: {detail}"
                ) from exc

    def set_motor(self, interface_or_motor_id: str | int, motor_id_or_command=None, **kwargs: float) -> MitCommand:
        if isinstance(interface_or_motor_id, int):
            motor_id = int(interface_or_motor_id) & 0xFF
            key = self._key_for_motor_id(motor_id)
            if isinstance(motor_id_or_command, MitCommand):
                command = motor_id_or_command.clamped()
            else:
                command = self.commands[key].replace(**kwargs)
        else:
            key = (str(interface_or_motor_id), int(motor_id_or_command) & 0xFF)
            command = self.commands[key].replace(**kwargs)
        self._validate_and_store(key, command)
        return command

    def set_many(self, commands: dict[tuple[str, int], dict[str, float]]) -> dict[tuple[str, int], MitCommand]:
        updated: dict[tuple[str, int], MitCommand] = {}
        for (interface, motor_id), kwargs in commands.items():
            updated[(interface, int(motor_id) & 0xFF)] = self.set_motor(interface, motor_id, **kwargs)
        return updated

    def set_all(self, **kwargs: float) -> dict[tuple[str, int], MitCommand]:
        with self._command_lock:
            keys = tuple(self.commands)
        return {key: self.set_motor(key[0], key[1], **kwargs) for key in keys}

    def snapshot_feedback(self) -> dict[tuple[str, int], TimedFeedback]:
        with self._feedback_lock:
            return dict(self.feedbacks)

    def get_timed_feedback(self, motor_id: int) -> TimedMotorFeedback | None:
        try:
            key = self._key_for_motor_id(int(motor_id) & 0xFF)
        except ValueError:
            return None
        with self._feedback_lock:
            timed = self.feedbacks.get(key)
        if timed is None:
            return None
        return TimedMotorFeedback(value=timed.feedback, updated_at=timed.updated_at, seq=timed.sequence)

    def set_mechanical_zero(self, interface: str, motor_id: int) -> None:
        bus = self._buses.get(str(interface))
        if bus is None:
            raise RuntimeError(f"CAN bus is not open: {interface}")
        self._send(bus, build_set_mechanical_zero_frame(motor_id, self.master_id))

    def set_can_id(self, interface: str, motor_id: int, new_id: int) -> None:
        bus = self._buses.get(str(interface))
        if bus is None:
            raise RuntimeError(f"CAN bus is not open: {interface}")
        self._send(bus, build_set_can_id_frame(motor_id, new_id, self.master_id))

    def _validate_and_store(self, key: tuple[str, int], command: MitCommand) -> None:
        with self._command_lock:
            if key not in self.commands:
                raise ValueError(f"Unknown motor: {key[0]} id={key[1]}")
            cfg = self.motor_configs.get(key[1])
            if cfg is not None:
                validated = cfg.validate_command(command)
                if validated is None:
                    return
                command = validated
            self.commands[key] = command.clamped()

    def _key_for_motor_id(self, motor_id: int) -> tuple[str, int]:
        with self._command_lock:
            keys = [key for key in self.commands if key[1] == motor_id]
        if len(keys) != 1:
            raise ValueError(f"Unknown or ambiguous RS02 motor ID: 0x{motor_id:02X}")
        return keys[0]

    def _open_buses(self) -> None:
        assert can is not None
        for channel in self.channels:
            self._buses[channel.interface] = can.Bus(interface="socketcan", channel=channel.interface)

    def _start_receivers(self) -> None:
        for channel in self.channels:
            thread = threading.Thread(
                target=self._recv_loop,
                args=(channel,),
                name=f"rs02-rx-{channel.interface}",
                daemon=True,
            )
            thread.start()
            self._rx_threads.append(thread)

    def _enter_mit_mode(self) -> None:
        enabled = set(self.commands)
        for channel in self.channels:
            bus = self._buses[channel.interface]
            for motor_id in channel.motor_ids:
                motor_id = int(motor_id) & 0xFF
                self._send(bus, build_stop_frame(motor_id, self.master_id, clear_error=False))
                time.sleep(0.01)
                if (channel.interface, motor_id) not in enabled:
                    continue
                self._send(bus, build_set_run_mode_frame(motor_id, self.master_id))
                time.sleep(0.01)
                self._send(bus, build_enable_frame(motor_id, self.master_id))
                time.sleep(0.01)

    def _control_loop(self) -> None:
        period = 1.0 / self.rate_hz
        next_time = time.monotonic()
        while self._running.is_set():
            with self._command_lock:
                commands = dict(self.commands)
            for (interface, motor_id), command in commands.items():
                bus = self._buses.get(interface)
                if bus is not None:
                    self._send(bus, build_motion_control_frame(motor_id, command))
                    if self.logger is not None:
                        self.logger.log_command(interface, motor_id, command)
                    time.sleep(0.001)
            next_time += period
            delay = next_time - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_time = time.monotonic()

    def _send_safe_stop(self) -> None:
        zero = MitCommand(torque=0.0, angle=0.0, speed=0.0, kp=0.0, kd=0.0)
        for channel in self.channels:
            bus = self._buses.get(channel.interface)
            if bus is None:
                continue
            for motor_id in channel.motor_ids:
                try:
                    self._send(bus, build_motion_control_frame(motor_id, zero))
                    if self.logger is not None:
                        self.logger.log_command(channel.interface, motor_id, zero)
                    time.sleep(0.005)
                    self._send(bus, build_stop_frame(motor_id, self.master_id, clear_error=False))
                    time.sleep(0.005)
                except Exception:
                    pass

    def _recv_loop(self, channel: ChannelConfig) -> None:
        bus = self._buses[channel.interface]
        expected_ids = {int(motor_id) & 0xFF for motor_id in channel.motor_ids}
        while self._running.is_set():
            try:
                msg = bus.recv(timeout=0.05)
            except Exception:
                time.sleep(0.05)
                continue
            if msg is None:
                continue
            frame = FeedbackFrame(msg.arbitration_id, bytes(msg.data), bool(msg.is_extended_id))
            parsed = parse_feedback_frame(frame, expected_ids)
            if parsed is not None:
                motor_id, feedback = parsed
                with self._feedback_lock:
                    self._sequence += 1
                    self.feedbacks[(channel.interface, motor_id)] = TimedFeedback(
                        feedback=feedback,
                        updated_at=time.monotonic(),
                        sequence=self._sequence,
                    )
                if self.logger is not None:
                    self.logger.log_feedback(channel.interface, motor_id, feedback)
                continue
            parsed_parameter = parse_parameter_frame(frame, expected_ids)
            if parsed_parameter is None:
                continue
            motor_id, index, value = parsed_parameter
            with self._feedback_lock:
                self._sequence += 1
                self.parameters[(channel.interface, motor_id, index)] = TimedParameter(
                    index=index,
                    value=value,
                    updated_at=time.monotonic(),
                    sequence=self._sequence,
                )

    @staticmethod
    def _send(bus: "can.BusABC", frame: CanFrame) -> None:
        _send_frame(bus, frame, timeout=0.2)


RS02MitController = RS02CanHubController
