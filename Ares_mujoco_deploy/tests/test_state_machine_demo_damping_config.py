from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

from examples.state_machine_demo import parse_stdin_command


def test_parse_stdin_command_accepts_damping_alias() -> None:
    assert parse_stdin_command(" damping \n") == "damping"
    assert parse_stdin_command("M\n") == "m"
    assert parse_stdin_command("RESET\n") == "reset"


def test_print_config_includes_damping_parameters() -> None:
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "examples" / "state_machine_demo.py"),
            "--print-config",
            "--no-viewer",
            "--damping-kp",
            "7.5",
            "--damping-kd",
            "2.25",
        ],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    config = yaml.safe_load(result.stdout)

    assert config["state_machine"]["damping_kp"] == 7.5
    assert config["state_machine"]["damping_kd"] == 2.25
