from pathlib import Path
import sys
import unittest

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from sim.ares2w_simulation import Ares2wSimulation


class Ares2wSimulationTest(unittest.TestCase):
    def test_deploy_scene_keeps_closed_chains_and_only_drives_active_joints(self):
        sim = Ares2wSimulation()
        model = sim.model
        self.assertEqual(model.neq, 4)
        self.assertEqual(model.nu, 16)
        driven = {model.joint(int(joint)).name for joint in model.actuator_trnid[:, 0]}
        for leg in ("FL", "FR", "RL", "RR"):
            self.assertIn(f"{leg}_chain1_joint", driven)
            self.assertNotIn(f"{leg}_chain2_joint", driven)
            self.assertNotIn(f"{leg}_calf_joint", driven)
            wheel = model.joint(f"{leg}_w_joint")
            self.assertIn(wheel.name, driven)
            self.assertFalse(wheel.limited[0])
        self.assertNotIn("RLcalf_joint", driven)
        self.assertLess(np.max(sim.closure_errors()), 1e-4)

    def test_body_velocity_projects_to_continuous_wheel_speed(self):
        sim = Ares2wSimulation()
        sim.set_body_velocity(0.25, 0.0, 0.0)
        np.testing.assert_allclose(sim.wheel_speed_targets(), 0.25 / 0.037, atol=0.15)
        sim.set_body_velocity(0.0, 0.0, 0.5)
        targets = sim.wheel_speed_targets()
        self.assertTrue(np.all(targets[[0, 2]] < 0.0))
        self.assertTrue(np.all(targets[[1, 3]] > 0.0))

    def test_roll_moves_forward_past_one_wheel_revolution(self):
        sim = Ares2wSimulation()
        sim.set_body_velocity(0.25, 0.0, 0.0)
        for _ in range(2500):
            sim.step("roll")
        self.assertGreater(sim.data.qpos[0], 0.45)
        self.assertLess(abs(sim.data.qpos[1]), 0.05)
        wheel_qpos = sim.model.jnt_qposadr[sim.wheel_joints]
        self.assertTrue(np.all(sim.data.qpos[wheel_qpos] > 2 * np.pi))

    def test_large_finite_velocity_saturates_without_invalid_torque(self):
        sim = Ares2wSimulation()
        sim.set_body_velocity(1.79e308, 1.79e308, -1.79e308)
        with np.errstate(over="raise", invalid="raise"):
            self.assertTrue(np.all(np.abs(sim.wheel_speed_targets()) <= 25.0))
            sim.step("roll")
        self.assertTrue(np.all(np.isfinite(sim.data.ctrl)))

    def test_body_velocity_rejects_nonfinite_values(self):
        sim = Ares2wSimulation()
        with self.assertRaises(ValueError):
            sim.set_body_velocity(0.0, np.nan, 0.0)

    def test_free_base_steps_and_lands_all_four_wheels(self):
        sim = Ares2wSimulation()
        flight = np.zeros(4, dtype=bool)
        landed = np.zeros(4, dtype=bool)
        max_closure_error = 0.0
        for tick in range(4000):
            sim.step("step")
            if tick % 10 == 0:
                contacting = sim.wheel_contacts()
                flight |= (~contacting) & (sim.wheel_clearances() > 0.015)
                landed |= flight & contacting
                max_closure_error = max(max_closure_error, np.max(sim.closure_errors()))
        self.assertTrue(np.all(landed), landed)
        self.assertLess(np.linalg.norm(sim.data.qpos[:2]), 0.08)
        self.assertGreater(sim.data.qpos[2], 0.25)
        self.assertGreater(sim.data.xmat[sim.base_id, 8], 0.93)
        self.assertLess(max_closure_error, 0.005)
        self.assertFalse(sim.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number)


if __name__ == "__main__":
    unittest.main()
