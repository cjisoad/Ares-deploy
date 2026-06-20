from __future__ import annotations

import math
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from sim.ares_constants import CROUCH_POSE, JOINT_ORDER


MJCF_PATH = ROOT / "assets" / "Ares.xml"
MESH_ROOT = REPO_ROOT / "model" / "Ares" / "meshes"
LEGS = ("lf", "rf", "lb", "rb")
MAX_CONTACT_SPREAD = 0.015


def _numbers(value: str | None, default_size: int | None = None) -> np.ndarray:
    values = [] if value is None else [float(item) for item in value.split()]
    if default_size is not None and not values:
        values = [0.0] * default_size
    return np.asarray(values, dtype=np.float64)


def _quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array(
        [
            [1.0 - 2.0 * y * y - 2.0 * z * z, 2.0 * x * y - 2.0 * z * w, 2.0 * x * z + 2.0 * y * w],
            [2.0 * x * y + 2.0 * z * w, 1.0 - 2.0 * x * x - 2.0 * z * z, 2.0 * y * z - 2.0 * x * w],
            [2.0 * x * z - 2.0 * y * w, 2.0 * y * z + 2.0 * x * w, 1.0 - 2.0 * x * x - 2.0 * y * y],
        ],
        dtype=np.float64,
    )


def _axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c = math.cos(angle)
    s = math.sin(angle)
    one_minus_c = 1.0 - c
    return np.array(
        [
            [c + x * x * one_minus_c, x * y * one_minus_c - z * s, x * z * one_minus_c + y * s],
            [y * x * one_minus_c + z * s, c + y * y * one_minus_c, y * z * one_minus_c - x * s],
            [z * x * one_minus_c - y * s, z * y * one_minus_c + x * s, c + z * z * one_minus_c],
        ],
        dtype=np.float64,
    )


def _body_transform(body: ET.Element) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, 3] = _numbers(body.get("pos"), 3)
    if body.get("quat") is not None:
        transform[:3, :3] = _quat_to_matrix(_numbers(body.get("quat")))
    return transform


def _forward_kinematics(joint_pos: np.ndarray) -> dict[str, np.ndarray]:
    tree = ET.parse(MJCF_PATH)
    base = tree.getroot().find("./worldbody/body[@name='base_link']")
    assert base is not None
    joint_map = dict(zip(JOINT_ORDER, np.asarray(joint_pos, dtype=np.float64).reshape(12)))
    transforms: dict[str, np.ndarray] = {}

    def visit(body: ET.Element, parent_transform: np.ndarray) -> None:
        transform = parent_transform @ _body_transform(body)
        joint = body.find("joint")
        if joint is not None:
            joint_transform = np.eye(4, dtype=np.float64)
            joint_transform[:3, :3] = _axis_angle(
                _numbers(joint.get("axis"), 3),
                joint_map[joint.get("name")],
            )
            transform = transform @ joint_transform
        transforms[body.get("name")] = transform
        for child in body.findall("body"):
            visit(child, transform)

    visit(base, np.eye(4, dtype=np.float64))
    return transforms


def _binary_stl_vertices(path: Path) -> np.ndarray:
    data = path.read_bytes()
    triangle_count = struct.unpack("<I", data[80:84])[0]
    vertices = []
    offset = 84
    for _ in range(triangle_count):
        values = struct.unpack("<12fH", data[offset : offset + 50])
        coords = values[3:12]
        vertices.extend((coords[index], coords[index + 1], coords[index + 2]) for index in (0, 3, 6))
        offset += 50
    return np.asarray(vertices, dtype=np.float64)


def test_crouch_pose_puts_hip_bottoms_and_feet_within_15mm_contact_band() -> None:
    transforms = _forward_kinematics(CROUCH_POSE)
    contact_heights = []
    for leg in LEGS:
        foot_center_z = transforms[f"{leg}_foot_link"][2, 3]
        contact_heights.append(foot_center_z - 0.022)

        hip_vertices = _binary_stl_vertices(MESH_ROOT / f"{leg}_hip_link.STL")
        hip_world = (transforms[f"{leg}_hip_link"] @ np.c_[hip_vertices, np.ones(len(hip_vertices))].T).T[:, :3]
        contact_heights.append(float(np.min(hip_world[:, 2])))

    contact_heights = np.asarray(contact_heights, dtype=np.float64)
    assert float(np.max(contact_heights) - np.min(contact_heights)) <= MAX_CONTACT_SPREAD
