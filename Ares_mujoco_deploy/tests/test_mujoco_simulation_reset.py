from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class FakeModel:
    def __init__(self) -> None:
        self.opt = types.SimpleNamespace(timestep=0.0)


class FakeData:
    def __init__(self, _model: FakeModel) -> None:
        self.qpos = np.zeros(19, dtype=np.float64)
        self.qvel = np.zeros(18, dtype=np.float64)
        self.ctrl = np.zeros(12, dtype=np.float64)
        self.sensordata = np.zeros(6, dtype=np.float64)


mujoco_stub = types.ModuleType("mujoco")
mujoco_stub.__path__ = []
mujoco_stub.MjModel = types.SimpleNamespace(from_xml_path=lambda _path: FakeModel())
mujoco_stub.MjData = FakeData
mujoco_stub.mj_forward = lambda _model, _data: None
mujoco_stub.mj_step = lambda _model, _data: None
mujoco_stub.mjtFontScale = types.SimpleNamespace(mjFONTSCALE_100=0)
mujoco_stub.mjtGridPos = types.SimpleNamespace(mjGRID_TOPRIGHT=0)
sys.modules["mujoco"] = mujoco_stub
sys.modules["mujoco.viewer"] = types.SimpleNamespace(launch_passive=lambda *_args, **_kwargs: None)

from sim.ares_constants import CROUCH_POSE, DEFAULT_BASE_QUAT, STAND_POSE
from sim.ares_mujoco_simulation import AresMuJoCoSimulation


def test_reset_restores_initial_pose_and_clears_runtime_commands() -> None:
    sim = AresMuJoCoSimulation(use_viewer=False, initial_joint_pos=CROUCH_POSE, verbose=False)
    sim.step_count = 42
    sim.timestamp = 0.042
    sim.kp_cmd[:] = 99.0
    sim.kd_cmd[:] = 88.0
    sim.pos_cmd[:] = STAND_POSE.reshape(12, 1)
    sim.vel_cmd[:] = 3.0
    sim.tau_ff[:] = 2.0
    sim.input_tq[:] = 1.0
    sim.data.ctrl[:] = 1.0
    sim.data.qpos[0:3] = [1.0, -2.0, 0.1]
    sim.data.qpos[3:7] = [0.0, 1.0, 0.0, 0.0]
    sim.data.qpos[7:19] = STAND_POSE
    sim.data.qvel[:] = 4.0

    sim.reset()

    assert sim.step_count == 0
    assert sim.timestamp == 0.0
    np.testing.assert_allclose(sim.data.qpos[0:2], np.zeros(2))
    assert sim.data.qpos[2] == sim.base_height
    np.testing.assert_allclose(sim.data.qpos[3:7], DEFAULT_BASE_QUAT)
    np.testing.assert_allclose(sim.data.qpos[7:19], CROUCH_POSE)
    np.testing.assert_allclose(sim.data.qvel, np.zeros(18))
    np.testing.assert_allclose(sim.data.ctrl, np.zeros(12))
    np.testing.assert_allclose(sim.kp_cmd, np.zeros((12, 1)))
    np.testing.assert_allclose(sim.kd_cmd, np.zeros((12, 1)))
    np.testing.assert_allclose(sim.vel_cmd, np.zeros((12, 1)))
    np.testing.assert_allclose(sim.tau_ff, np.zeros((12, 1)))
    np.testing.assert_allclose(sim.input_tq, np.zeros((12, 1)))
    np.testing.assert_allclose(sim.pos_cmd.flatten(), CROUCH_POSE)
