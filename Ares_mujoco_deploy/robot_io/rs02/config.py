from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_rs02_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}
    if not isinstance(config, dict):
        raise ValueError(f"RS02 config must be a YAML mapping: {path}")
    return config


def require_section(config: dict[str, Any], name: str) -> dict[str, Any]:
    section = config.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Missing or invalid RS02 config section: {name}")
    return section


def require_live_rl_imu(config: dict[str, Any]) -> str:
    """Return configured IMU source or reject live RL control.

    RS02 CANHub feedback only contains joint state. Live RL also needs body
    orientation/angular velocity, so it is disabled until an IMU source is
    explicitly configured.
    """
    rl = config.get("rl", {})
    if not isinstance(rl, dict):
        raise ValueError("Missing or invalid RS02 config section: rl")
    if not bool(rl.get("allow_live", False)):
        raise RuntimeError("Live RL is disabled. Configure rl.allow_live and an IMU source before using RL.")
    imu_source = rl.get("imu_source")
    if not isinstance(imu_source, str) or not imu_source.strip():
        raise RuntimeError("Live RL requires a configured IMU source.")
    return imu_source.strip()
