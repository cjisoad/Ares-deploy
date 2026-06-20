from __future__ import annotations

import sys
from pathlib import Path

import mujoco


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(REPO_ROOT))

from Ares_mujoco_deploy.tools.convert_ares_urdf_to_mjcf import OUTPUT_PATH, main


def test_converter_writes_foot_sphere_collisions() -> None:
    main()
    model = mujoco.MjModel.from_xml_path(str(OUTPUT_PATH))

    for leg in ("lf", "rf", "lb", "rb"):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_foot_link")
        geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_foot_link_collision")

        assert body_id >= 0
        assert geom_id >= 0
        assert model.geom_bodyid[geom_id] == body_id
        assert model.geom_type[geom_id] == mujoco.mjtGeom.mjGEOM_SPHERE
        assert model.geom_size[geom_id, 0] == 0.022
