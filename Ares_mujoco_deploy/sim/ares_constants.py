from __future__ import annotations

import numpy as np


DT = 0.001
STAND_BASE_HEIGHT = 0.32
DEFAULT_BASE_HEIGHT = STAND_BASE_HEIGHT
DEFAULT_TORQUE_LIMIT = 17.0
DEFAULT_BASE_QUAT = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

JOINT_ORDER = [
    "lf_hip_base_joint",
    "lf_thigh_hip_joint",
    "lf_calf_thigh_joint",
    "rf_hip_base_joint",
    "rf_thigh_hip_joint",
    "rf_calf_thigh_joint",
    "lb_hip_base_joint",
    "lb_thigh_hip_joint",
    "lb_calf_thigh_joint",
    "rb_hip_base_joint",
    "rb_thigh_hip_joint",
    "rb_calf_thigh_joint",
]

STAND_POSE = np.array(
    [
        0.0916,
        -0.1368,
        0.0355,
        -0.0258,
        -0.0159,
        -0.0640,
        -0.0504,
        0.2712,
        -0.9024,
        0.2263,
        0.1362,
        0.2655,
    ],
    dtype=np.float32,
)
CROUCH_POSE = np.array(
    [
        0.1000,
        -1.6031,
        0.8000,
        -0.0165,
        1.5592,
        -0.8100,
        -0.0616,
        -1.3158,
        -0.1600,
        0.2322,
        1.7753,
        -0.4100,
    ],
    dtype=np.float32,
)
DEFAULT_STAND = STAND_POSE
