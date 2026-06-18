"""RS02 private protocol helpers for RobStride USB_CANHUB SocketCAN ports."""

from __future__ import annotations

import struct
from dataclasses import dataclass


P_MIN, P_MAX = -12.57, 12.57
V_MIN, V_MAX = -44.0, 44.0
KP_MIN, KP_MAX = 0.0, 500.0
KD_MIN, KD_MAX = 0.0, 5.0
T_MIN, T_MAX = -17.0, 17.0

COMM_MOTION_CONTROL = 0x01
COMM_MOTOR_FEEDBACK = 0x02
COMM_MOTOR_ENABLE = 0x03
COMM_MOTOR_STOP = 0x04
COMM_SET_MECHANICAL_ZERO = 0x06
COMM_SET_CAN_ID = 0x07
COMM_GET_SINGLE_PARAMETER = 0x11
COMM_SET_SINGLE_PARAMETER = 0x12

RUN_MODE_INDEX = 0x7005
MECH_POS_INDEX = 0x7019
MIT_RUN_MODE = 0

DEFAULT_MASTER_ID = 0xFD


@dataclass(frozen=True)
class CanFrame:
    arbitration_id: int
    data: bytes
    is_extended_id: bool = True


FeedbackFrame = CanFrame


@dataclass(frozen=True)
class MitCommand:
    torque: float = 0.0
    angle: float = 0.0
    speed: float = 0.0
    kp: float = 0.0
    kd: float = 1.0

    def clamped(self) -> "MitCommand":
        return MitCommand(
            torque=clamp(self.torque, T_MIN, T_MAX),
            angle=clamp(self.angle, P_MIN, P_MAX),
            speed=clamp(self.speed, V_MIN, V_MAX),
            kp=clamp(self.kp, KP_MIN, KP_MAX),
            kd=clamp(self.kd, KD_MIN, KD_MAX),
        )

    def replace(self, **kwargs: float) -> "MitCommand":
        values = {
            "torque": self.torque,
            "angle": self.angle,
            "speed": self.speed,
            "kp": self.kp,
            "kd": self.kd,
        }
        unknown = sorted(set(kwargs) - set(values))
        if unknown:
            raise ValueError(f"Unknown MIT command field(s): {', '.join(unknown)}")
        values.update({key: float(value) for key, value in kwargs.items()})
        return MitCommand(**values).clamped()


RS02MitCommand = MitCommand


@dataclass(frozen=True)
class MotorFeedback:
    angle: float
    speed: float
    torque: float
    temperature_c: float
    error_code: int
    mode_state: int


@dataclass(frozen=True)
class TimedMotorFeedback:
    value: MotorFeedback
    updated_at: float
    seq: int


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, float(value)))


def float_to_uint(value: float, low: float, high: float, bits: int = 16) -> int:
    value = clamp(value, low, high)
    span = high - low
    return int((value - low) * ((1 << bits) - 1) / span)


def uint_to_float(value: int, low: float, high: float, bits: int = 16) -> float:
    span = (1 << bits) - 1
    return (high - low) * int(value) / span + low


def build_private_id(comm_type: int, motor_id: int, data_field: int = DEFAULT_MASTER_ID) -> int:
    return ((int(comm_type) & 0x1F) << 24) | ((int(data_field) & 0xFFFF) << 8) | (int(motor_id) & 0xFF)


def build_enable_frame(motor_id: int, master_id: int = DEFAULT_MASTER_ID) -> CanFrame:
    return CanFrame(build_private_id(COMM_MOTOR_ENABLE, motor_id, master_id), bytes(8), True)


def build_stop_frame(
    motor_id: int,
    master_id: int = DEFAULT_MASTER_ID,
    clear_error: bool = False,
) -> CanFrame:
    return CanFrame(
        build_private_id(COMM_MOTOR_STOP, motor_id, master_id),
        bytes([1 if clear_error else 0, 0, 0, 0, 0, 0, 0, 0]),
        True,
    )


def build_set_run_mode_frame(
    motor_id: int,
    master_id: int = DEFAULT_MASTER_ID,
    mode: int = MIT_RUN_MODE,
) -> CanFrame:
    data = bytearray(8)
    data[0:2] = RUN_MODE_INDEX.to_bytes(2, "little")
    data[4] = int(mode) & 0xFF
    return CanFrame(build_private_id(COMM_SET_SINGLE_PARAMETER, motor_id, master_id), bytes(data), True)


def build_get_parameter_frame(
    motor_id: int,
    master_id: int = DEFAULT_MASTER_ID,
    index: int = MECH_POS_INDEX,
) -> CanFrame:
    data = bytearray(8)
    data[0:2] = int(index).to_bytes(2, "little")
    return CanFrame(build_private_id(COMM_GET_SINGLE_PARAMETER, motor_id, master_id), bytes(data), True)


def build_set_mechanical_zero_frame(
    motor_id: int,
    master_id: int = DEFAULT_MASTER_ID,
) -> CanFrame:
    return CanFrame(
        build_private_id(COMM_SET_MECHANICAL_ZERO, motor_id, master_id),
        bytes([1, 0, 0, 0, 0, 0, 0, 0]),
        True,
    )


def build_set_can_id_frame(
    motor_id: int,
    new_id: int,
    master_id: int = DEFAULT_MASTER_ID,
) -> CanFrame:
    arbitration_id = (
        ((COMM_SET_CAN_ID & 0x1F) << 24)
        | ((int(new_id) & 0xFF) << 16)
        | ((int(master_id) & 0xFF) << 8)
        | (int(motor_id) & 0xFF)
    )
    return CanFrame(arbitration_id, bytes(8), True)


def build_motion_control_frame(motor_id: int, command: MitCommand) -> CanFrame:
    command = command.clamped()
    torque_raw = float_to_uint(command.torque, T_MIN, T_MAX)
    arbitration_id = build_private_id(COMM_MOTION_CONTROL, motor_id, torque_raw)

    data = bytearray(8)
    values = (
        float_to_uint(command.angle, P_MIN, P_MAX),
        float_to_uint(command.speed, V_MIN, V_MAX),
        float_to_uint(command.kp, KP_MIN, KP_MAX),
        float_to_uint(command.kd, KD_MIN, KD_MAX),
    )
    for offset, raw in zip((0, 2, 4, 6), values):
        data[offset] = (raw >> 8) & 0xFF
        data[offset + 1] = raw & 0xFF
    return CanFrame(arbitration_id, bytes(data), True)


def parse_parameter_frame(
    frame: FeedbackFrame,
    expected_motor_ids: set[int] | frozenset[int],
) -> tuple[int, int, float | int] | None:
    if not frame.is_extended_id:
        return None

    arbitration_id = int(frame.arbitration_id)
    comm_type = (arbitration_id >> 24) & 0x1F
    source_motor_id = (arbitration_id >> 8) & 0xFF
    if comm_type != COMM_GET_SINGLE_PARAMETER or source_motor_id not in expected_motor_ids:
        return None

    data = bytes(frame.data)
    if len(data) < 8:
        return None

    index = data[0] | (data[1] << 8)
    if index == RUN_MODE_INDEX:
        value: float | int = data[4]
    else:
        value = struct.unpack("<f", data[4:8])[0]
    return source_motor_id, index, value


def parse_feedback_frame(
    frame: FeedbackFrame,
    expected_motor_ids: set[int] | frozenset[int],
) -> tuple[int, MotorFeedback] | None:
    if not frame.is_extended_id:
        return None

    arbitration_id = int(frame.arbitration_id)
    comm_type = (arbitration_id >> 24) & 0x1F
    source_motor_id = (arbitration_id >> 8) & 0xFF
    if comm_type != COMM_MOTOR_FEEDBACK or source_motor_id not in expected_motor_ids:
        return None

    data = bytes(frame.data)
    if len(data) < 8:
        return None

    return (
        source_motor_id,
        MotorFeedback(
            angle=uint_to_float((data[0] << 8) | data[1], P_MIN, P_MAX),
            speed=uint_to_float((data[2] << 8) | data[3], V_MIN, V_MAX),
            torque=uint_to_float((data[4] << 8) | data[5], T_MIN, T_MAX),
            temperature_c=((data[6] << 8) | data[7]) * 0.1,
            error_code=(arbitration_id >> 16) & 0x3F,
            mode_state=(arbitration_id >> 22) & 0x03,
        ),
    )


def parse_feedback(msg, expected_motor_ids: set[int]) -> tuple[int, MotorFeedback] | None:
    return parse_feedback_frame(
        FeedbackFrame(
            arbitration_id=msg.arbitration_id,
            data=bytes(msg.data),
            is_extended_id=bool(msg.is_extended_id),
        ),
        expected_motor_ids,
    )
