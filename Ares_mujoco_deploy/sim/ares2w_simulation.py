from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from control.ares2w_kinematics import Ares2wKinematics, LEG_NAMES, WHEEL_HALF_WIDTH, WHEEL_RADIUS
from control.config import PositionControlCommand, PositionControlConfig
from control.gait import GaitController
from control.stance_controller import StanceController
from control.swing_controller import SwingController


DEFAULT_SCENE = Path(__file__).resolve().parents[2] / "model" / "Ares2w" / "scene.xml"
MOTOR_PARTS = ("hip", "thigh", "chain1")
LEG_KP = np.tile([105.0, 105.0, 110.0], 4)
LEG_KD = np.tile([2.5, 2.5, 2.5], 4)
STANDING_CENTERS = np.array([
    [0.315, 0.1815, -0.35],
    [0.315, -0.1815, -0.35],
    [-0.250, 0.1815, -0.35],
    [-0.250, -0.1815, -0.35],
])
CONTROL_INTERVAL = 5
MAX_WHEEL_SPEED = 25.0


def load_model(scene: Path = DEFAULT_SCENE) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(scene))
    for leg, axial_offset in zip(LEG_NAMES, (-0.010, 0.010, -0.010, 0.010)):
        joint = spec.joint(f"{leg}_w_joint")
        joint.limited = mujoco.mjtLimited.mjLIMITED_FALSE
        joint.armature = 0.00015
        # Newer MuJoCo releases expose linear and nonlinear damping coefficients together.
        damping = joint.damping
        if isinstance(damping, np.ndarray):
            damping[0] = 0.003
        else:
            joint.damping = 0.003
        wheel = spec.body(f"{leg}_w")
        center = (0.0, 0.0, axial_offset)
        collision = spec.geom(f"{leg}_w_collision_1")
        collision.contype = collision.conaffinity = 0
        wheel.add_site(name=f"{leg}_wheel_center", pos=center, size=[0.003] * 3, group=4)
        wheel.add_geom(
            name=f"{leg}_tire", type=mujoco.mjtGeom.mjGEOM_CYLINDER, pos=center,
            size=(WHEEL_RADIUS, WHEEL_HALF_WIDTH, 0.0), group=3, condim=3,
            friction=(1.05, 0.005, 0.0001),
        )
        spec.equality(f"{leg}_closure").solref = (0.004, 1.0)
    return spec.compile()


class Ares2wSimulation:
    def __init__(self, scene: Path = DEFAULT_SCENE) -> None:
        self.model = load_model(scene)
        self.data = mujoco.MjData(self.model)
        self.base_id = self.model.body("base_link").id
        self.kinematics = Ares2wKinematics(self.model)
        self.leg_actuators = np.array([
            self.model.actuator(f"{leg}_{part}").id for leg in LEG_NAMES for part in MOTOR_PARTS
        ])
        self.wheel_actuators = np.array([self.model.actuator(f"{leg}_wheel").id for leg in LEG_NAMES])
        wheel_joints = np.array([self.model.joint(f"{leg}_w_joint").id for leg in LEG_NAMES])
        self.wheel_joints = wheel_joints
        self.wheel_dofs = self.model.jnt_dofadr[wheel_joints]
        self.tires = np.array([self.model.geom(f"{leg}_tire").id for leg in LEG_NAMES])
        self.ground = self.model.geom("ground").id
        config = PositionControlConfig(
            dt=CONTROL_INTERVAL * self.model.opt.timestep,
            overlap_time=0.10, swing_time=0.24, z_clearance=0.060,
        )
        self.gait = GaitController(config)
        self.stance = StanceController(config)
        self.swing = SwingController(config, STANDING_CENTERS.T)
        self._body_velocity = np.zeros(3)
        self._hold_pose: tuple[np.ndarray, float] | None = None
        home = self.kinematics.data.site_xpos[self.kinematics.wheels].copy()
        for progress in np.linspace(0.0, 1.0, 41)[1:]:
            self.leg_targets = self.kinematics.solve(home + progress * (STANDING_CENTERS - home))
        self.nominal_centers = self.kinematics.data.site_xpos[self.kinematics.wheels].copy()
        if np.max(np.abs(self.nominal_centers - STANDING_CENTERS)) > 0.002:
            raise ValueError("Ares2w standing pose is outside the modeled linkage workspace")
        self.data.qpos[:] = self.kinematics.data.qpos
        self.data.qpos[2] = -self.nominal_centers[:, 2].min() + WHEEL_RADIUS + 0.001
        self.foot_targets = self.nominal_centers.T.copy()
        self.contacts = np.ones(4, dtype=bool)
        self._mode = "stand"
        self._ticks = 0
        mujoco.mj_forward(self.model, self.data)

    def set_body_velocity(self, vx: float, vy: float, yaw_rate: float) -> None:
        """Set wheel command in the base frame, in m/s and rad/s."""
        velocity = np.array([vx, vy, yaw_rate], dtype=float)
        if not np.all(np.isfinite(velocity)):
            raise ValueError("Body velocity must be finite")
        self._body_velocity[:] = velocity
        if np.any(velocity):
            self._hold_pose = None

    def wheel_speed_targets(self) -> np.ndarray:
        """Return the requested body velocity projected onto each wheel, before gait feedback."""
        return self._project_wheel_speeds(self._body_velocity)

    def _project_wheel_speeds(self, velocity: np.ndarray) -> np.ndarray:
        rotation = self.data.xmat[self.base_id].reshape(3, 3)
        centers = self.data.site_xpos[self.kinematics.wheels] - self.data.xpos[self.base_id]
        centers = centers @ rotation
        # Scale before forming the twist at each wheel to keep even large inputs finite.
        scale = max(1.0, float(np.max(np.abs(velocity))))
        vx, vy, yaw_rate = velocity / scale
        velocities = np.column_stack((vx - yaw_rate * centers[:, 1],
                                      vy + yaw_rate * centers[:, 0], np.zeros(4)))
        axes = self.data.xaxis[self.wheel_joints]
        rolling_directions = np.cross(axes, [0.0, 0.0, 1.0])
        length = np.linalg.norm(rolling_directions, axis=1, keepdims=True)
        rolling_directions /= np.maximum(length, 1e-9)
        speeds = np.sum(velocities * (rolling_directions @ rotation), axis=1) / WHEEL_RADIUS
        limit = MAX_WHEEL_SPEED / scale
        return np.clip(np.clip(speeds, -limit, limit) * scale, -MAX_WHEEL_SPEED, MAX_WHEEL_SPEED)

    def closure_errors(self) -> np.ndarray:
        positions = self.data.site_xpos
        return np.linalg.norm(positions[self.kinematics.tips] - positions[self.kinematics.pins], axis=1)

    def wheel_clearances(self) -> np.ndarray:
        axis_z = self.data.xaxis[self.wheel_joints, 2]
        extent = WHEEL_RADIUS * np.sqrt(np.maximum(0.0, 1.0 - axis_z**2))
        extent += WHEEL_HALF_WIDTH * np.abs(axis_z)
        return self.data.site_xpos[self.kinematics.wheels, 2] - extent

    def wheel_contacts(self) -> np.ndarray:
        touching_ground = set()
        for contact in self.data.contact:
            if contact.geom1 == self.ground:
                touching_ground.add(contact.geom2)
            elif contact.geom2 == self.ground:
                touching_ground.add(contact.geom1)
        return np.array([tire in touching_ground for tire in self.tires])

    def step(self, mode: str = "step") -> None:
        """Advance one physics step in stand, step (gait), or roll mode."""
        if mode not in ("stand", "step", "roll"):
            raise ValueError(f"Unknown Ares2w mode: {mode}")
        if mode != self._mode:
            self._mode = mode
            self._ticks = 0
            self._hold_pose = None
        if self._ticks % CONTROL_INTERVAL == 0:
            self._update_leg_targets(mode)
        self._ticks += 1
        q = self.data.qpos[self.kinematics.driven_qpos]
        qd = self.data.qvel[self.kinematics.driven_dofs]
        leg_torques = LEG_KP * (self.leg_targets - q) - LEG_KD * qd
        wheel_targets = self._project_wheel_speeds(self._wheel_command(mode))
        wheel_torques = 0.35 * (wheel_targets * self.contacts - self.data.qvel[self.wheel_dofs])
        self.data.ctrl[self.leg_actuators] = leg_torques
        self.data.ctrl[self.wheel_actuators] = wheel_torques
        np.clip(self.data.ctrl, *self.model.actuator_ctrlrange.T, out=self.data.ctrl)
        mujoco.mj_step(self.model, self.data)
        # mj_step integrates qpos after the position pipeline; refresh the public geometry.
        mujoco.mj_forward(self.model, self.data)

    def _wheel_command(self, mode: str) -> np.ndarray:
        if mode == "stand":
            return np.zeros(3)
        if mode == "roll" or np.any(self._body_velocity):
            return self._body_velocity

        # Use simulated base odometry to limit drift during zero-command stepping.
        rotation = self.data.xmat[self.base_id].reshape(3, 3)
        position = self.data.xpos[self.base_id]
        yaw = float(np.arctan2(rotation[1, 0], rotation[0, 0]))
        if self._hold_pose is None:
            self._hold_pose = (position.copy(), yaw)
        origin, heading = self._hold_pose
        forward_error = (origin - position) @ rotation[:, 0]
        yaw_error = np.arctan2(np.sin(heading - yaw), np.cos(heading - yaw))
        return np.array([
            np.clip(3.0 * forward_error, -0.23, 0.23),
            0.0,
            np.clip(2.0 * yaw_error, -0.6, 0.6),
        ])

    def _update_leg_targets(self, mode: str) -> None:
        reference = self.nominal_centers.T
        targets = reference.copy()
        if mode == "step":
            tick = self._ticks // CONTROL_INTERVAL
            self.contacts = self.gait.contacts(tick).astype(bool)
            phase = self.gait.swing_phase(tick)
            command = PositionControlCommand(height=float(np.mean(reference[2])))
            for index, contact in enumerate(self.contacts):
                if contact:
                    targets[:, index] = self.stance.next_foot_location(index, self.foot_targets, command)
                else:
                    targets[:, index] = self.swing.next_foot_location(phase, index, self.foot_targets, command, reference)
        else:
            self.contacts[:] = True
        self.foot_targets = targets
        self.leg_targets = self.kinematics.solve(targets.T)
