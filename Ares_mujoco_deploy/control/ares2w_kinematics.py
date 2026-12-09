from __future__ import annotations

import mujoco
import numpy as np


LEG_NAMES = ("FL", "FR", "RL", "RR")
WHEEL_RADIUS = 0.037
WHEEL_HALF_WIDTH = 0.010


class Ares2wKinematics:
    """Wheel-center IK on the MJCF linkage, in the body frame."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.wheels = np.array([model.site(f"{leg}_wheel_center").id for leg in LEG_NAMES])
        self.tips = np.array([model.site(f"{leg}_chain2_tip").id for leg in LEG_NAMES])
        self.pins = np.array([model.site(f"{leg}_calf_pin").id for leg in LEG_NAMES])
        joint_names = [
            (f"{leg}_hip_joint", f"{leg}_thigh_joint",
             "RLcalf_joint" if leg == "RL" else f"{leg}_calf_joint",
             f"{leg}_chain1_joint", f"{leg}_chain2_joint")
            for leg in LEG_NAMES
        ]
        joints = np.array([[model.joint(name).id for name in names] for names in joint_names])
        self.qpos = model.jnt_qposadr[joints]
        self.dofs = model.jnt_dofadr[joints]
        self.driven_qpos = self.qpos[:, [0, 1, 3]].ravel()
        self.driven_dofs = self.dofs[:, [0, 1, 3]].ravel()
        ranges = model.jnt_range[joints]
        limited = model.jnt_limited[joints].astype(bool)
        self.lower = np.where(limited, ranges[:, :, 0], -np.inf)
        self.upper = np.where(limited, ranges[:, :, 1], np.inf)
        self.jacobians = np.zeros((3, 3, model.nv))
        self.regularizer = np.eye(5) * 1e-6
        self._forward()

    def _forward(self) -> None:
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_comPos(self.model, self.data)

    def solve(self, targets: np.ndarray, iterations: int = 12) -> np.ndarray:
        """Return three motor angles per leg, keeping the previous linkage branch."""
        for _ in range(iterations):
            foot_error = targets - self.data.site_xpos[self.wheels]
            closure_error = self.data.site_xpos[self.pins] - self.data.site_xpos[self.tips]
            if max(np.max(np.abs(foot_error)), np.max(np.abs(closure_error))) < 2e-5:
                break
            for index, (wheel, tip, pin) in enumerate(zip(self.wheels, self.tips, self.pins)):
                for jac, site in zip(self.jacobians, (wheel, tip, pin)):
                    mujoco.mj_jacSite(self.model, self.data, jac, None, int(site))
                wheel_jac, tip_jac, pin_jac = self.jacobians
                dofs = self.dofs[index]
                jac = np.vstack((wheel_jac[:, dofs], 4.0 * (tip_jac - pin_jac)[:, dofs]))
                error = np.concatenate((foot_error[index], 4.0 * closure_error[index]))
                delta = np.linalg.solve(jac.T @ jac + self.regularizer, jac.T @ error)
                qpos = self.qpos[index]
                self.data.qpos[qpos] = np.clip(
                    self.data.qpos[qpos] + np.clip(delta, -0.12, 0.12),
                    self.lower[index],
                    self.upper[index],
                )
            self._forward()
        return self.data.qpos[self.driven_qpos].copy()
