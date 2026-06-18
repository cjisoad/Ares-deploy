from __future__ import annotations

import math
import struct
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from robot_io.rs02.protocol import (
    COMM_GET_SINGLE_PARAMETER,
    COMM_MOTION_CONTROL,
    COMM_MOTOR_ENABLE,
    COMM_MOTOR_FEEDBACK,
    COMM_MOTOR_STOP,
    COMM_SET_CAN_ID,
    COMM_SET_MECHANICAL_ZERO,
    COMM_SET_SINGLE_PARAMETER,
    MECH_POS_INDEX,
    MIT_RUN_MODE,
    RUN_MODE_INDEX,
    FeedbackFrame,
    MitCommand,
    MotorFeedback,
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
from robot_io.rs02.controller import ChannelConfig, MotorSessionLogger, RS02CanHubController


def test_enable_and_stop_frames_use_private_extended_id_layout() -> None:
    enable = build_enable_frame(motor_id=0x7F, master_id=0xFD)
    stop = build_stop_frame(motor_id=0x7F, master_id=0xFD, clear_error=True)

    assert enable.arbitration_id == (COMM_MOTOR_ENABLE << 24) | (0xFD << 8) | 0x7F
    assert enable.data == bytes(8)
    assert enable.is_extended_id is True
    assert stop.arbitration_id == (COMM_MOTOR_STOP << 24) | (0xFD << 8) | 0x7F
    assert stop.data == bytes([1, 0, 0, 0, 0, 0, 0, 0])
    assert stop.is_extended_id is True


def test_set_run_mode_frame_writes_run_mode_index_little_endian() -> None:
    frame = build_set_run_mode_frame(motor_id=0x02, master_id=0xFD, mode=MIT_RUN_MODE)

    assert frame.arbitration_id == (COMM_SET_SINGLE_PARAMETER << 24) | (0xFD << 8) | 0x02
    assert frame.data[:2] == RUN_MODE_INDEX.to_bytes(2, "little")
    assert frame.data[4] == MIT_RUN_MODE
    assert frame.is_extended_id is True


def test_get_parameter_frame_reads_mechanical_position_without_write_or_enable() -> None:
    frame = build_get_parameter_frame(motor_id=0x0A, master_id=0xFD, index=MECH_POS_INDEX)

    assert frame.arbitration_id == (COMM_GET_SINGLE_PARAMETER << 24) | (0xFD << 8) | 0x0A
    assert frame.data[:2] == MECH_POS_INDEX.to_bytes(2, "little")
    assert frame.data[2:] == b"\x00\x00\x00\x00\x00\x00"
    assert frame.is_extended_id is True


def test_zero_and_set_id_frames_match_rs02_private_protocol() -> None:
    zero = build_set_mechanical_zero_frame(motor_id=0x04, master_id=0xFD)
    set_id = build_set_can_id_frame(motor_id=0x04, new_id=0x0D, master_id=0xFD)

    assert zero.arbitration_id == (COMM_SET_MECHANICAL_ZERO << 24) | (0xFD << 8) | 0x04
    assert zero.data == bytes([1, 0, 0, 0, 0, 0, 0, 0])
    assert set_id.arbitration_id == (COMM_SET_CAN_ID << 24) | (0x0D << 16) | (0xFD << 8) | 0x04
    assert set_id.data == bytes(8)


def test_motion_control_frame_encodes_mit_fields_big_endian() -> None:
    frame = build_motion_control_frame(
        motor_id=0x01,
        command=MitCommand(torque=0.0, angle=0.0, speed=0.0, kp=250.0, kd=2.5),
    )

    assert frame.arbitration_id == (COMM_MOTION_CONTROL << 24) | (0x7FFF << 8) | 0x01
    assert frame.data == bytes.fromhex("7fff7fff7fff7fff")
    assert frame.is_extended_id is True


def test_parse_feedback_frame_decodes_type_2_feedback() -> None:
    raw = bytes.fromhex("7fff7fff7fff00fa")
    arbitration_id = (COMM_MOTOR_FEEDBACK << 24) | (2 << 22) | (0x03 << 16) | (0x01 << 8) | 0xFD

    feedback = parse_feedback_frame(FeedbackFrame(arbitration_id, raw, True), {0x01})

    assert feedback is not None
    motor_id, value = feedback
    assert motor_id == 0x01
    assert math.isclose(value.angle, 0.0, abs_tol=0.001)
    assert math.isclose(value.speed, 0.0, abs_tol=0.01)
    assert math.isclose(value.torque, 0.0, abs_tol=0.001)
    assert value.temperature_c == 25.0
    assert value.error_code == 0x03
    assert value.mode_state == 2


def test_parse_parameter_frame_decodes_mechanical_position_response() -> None:
    position = 0.075610
    raw = bytearray(8)
    raw[0:2] = MECH_POS_INDEX.to_bytes(2, "little")
    raw[4:8] = struct.pack("<f", position)
    arbitration_id = (COMM_GET_SINGLE_PARAMETER << 24) | (0x0A << 8) | 0xFD

    parsed = parse_parameter_frame(FeedbackFrame(arbitration_id, bytes(raw), True), {0x0A})

    assert parsed is not None
    motor_id, index, value = parsed
    assert motor_id == 0x0A
    assert index == MECH_POS_INDEX
    assert math.isclose(value, position, abs_tol=1e-6)


def test_motor_session_logger_writes_command_and_feedback_rows(tmp_path) -> None:
    logger = MotorSessionLogger(log_dir=tmp_path, clock=lambda: 12.345678, session_name="unit")
    command = MitCommand(torque=1.25, angle=-0.5, speed=0.75, kp=22.0, kd=0.8)

    logger.log_command("can_lf", 0x01, command)
    logger.log_feedback(
        "can_lf",
        0x01,
        MotorFeedback(
            angle=-0.45,
            speed=0.70,
            torque=1.10,
            temperature_c=32.5,
            error_code=3,
            mode_state=2,
        ),
    )
    path = logger.close()

    assert path is not None
    text = path.read_text(encoding="utf-8")
    assert "RS02 CANHub motor log" in text
    assert "time_s\tevent\tinterface\tmotor_id" in text
    assert "12.345678\tcommand\tcan_lf\t0x01\t-0.500000\t0.750000\t1.250000\t22.000000\t0.800000" in text
    assert "12.345678\tfeedback\tcan_lf\t0x01\t-0.450000\t0.700000\t1.100000\t\t\t32.50\t3\t2" in text


def test_canhub_controller_logs_command_samples_without_changing_command(tmp_path) -> None:
    logger = MotorSessionLogger(log_dir=tmp_path, clock=lambda: 1.0, session_name="controller")
    controller = RS02CanHubController(
        channels=(ChannelConfig("can_lf", (0x01,), "Left Front"),),
        auto_configure=False,
        logger=logger,
    )
    sent_frames = []

    class FakeBus:
        def send(self, msg, timeout=0.2) -> None:
            sent_frames.append((msg, timeout))

    class FakeCan:
        class Message:
            def __init__(self, arbitration_id, data, is_extended_id, is_remote_frame) -> None:
                self.arbitration_id = arbitration_id
                self.data = data
                self.is_extended_id = is_extended_id
                self.is_remote_frame = is_remote_frame

    import robot_io.rs02.controller as controller_module

    original_can = controller_module.can
    original_sleep = controller_module.time.sleep
    try:
        controller_module.can = FakeCan
        controller_module.time.sleep = lambda _delay: controller.running.clear()
        controller._buses["can_lf"] = FakeBus()
        command = controller.set_motor("can_lf", 0x01, angle=0.25, speed=0.1, torque=0.2, kp=5.0, kd=0.3)

        controller.running.set()
        controller._control_loop()
        path = logger.close()
    finally:
        controller_module.can = original_can
        controller_module.time.sleep = original_sleep

    assert command == MitCommand(torque=0.2, angle=0.25, speed=0.1, kp=5.0, kd=0.3)
    assert len(sent_frames) == 1
    assert path is not None
    text = path.read_text(encoding="utf-8")
    assert "1.000000\tcommand\tcan_lf\t0x01\t0.250000\t0.100000\t0.200000\t5.000000\t0.300000" in text


def test_canhub_controller_logs_feedback_samples_from_rx_loop(tmp_path) -> None:
    logger = MotorSessionLogger(log_dir=tmp_path, clock=lambda: 2.0, session_name="feedback")
    controller = RS02CanHubController(
        channels=(ChannelConfig("can_lf", (0x01,), "Left Front"),),
        auto_configure=False,
        logger=logger,
    )
    raw = bytes.fromhex("7fff7fff7fff00fa")
    arbitration_id = (COMM_MOTOR_FEEDBACK << 24) | (2 << 22) | (0x03 << 16) | (0x01 << 8) | 0xFD

    class FakeMsg:
        def __init__(self) -> None:
            self.arbitration_id = arbitration_id
            self.data = raw
            self.is_extended_id = True

    class FakeBus:
        def __init__(self) -> None:
            self.read = False

        def recv(self, timeout=0.05):
            if self.read:
                controller.running.clear()
                return None
            self.read = True
            return FakeMsg()

    controller._buses["can_lf"] = FakeBus()

    controller.running.set()
    controller._recv_loop(ChannelConfig("can_lf", (0x01,), "Left Front"))
    path = logger.close()

    assert controller.snapshot_feedback()[("can_lf", 0x01)].feedback.temperature_c == 25.0
    assert path is not None
    text = path.read_text(encoding="utf-8")
    assert "2.000000\tfeedback\tcan_lf\t0x01" in text
    assert "\t25.00\t3\t2" in text
