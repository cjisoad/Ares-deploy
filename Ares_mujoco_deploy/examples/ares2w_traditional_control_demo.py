from __future__ import annotations

import argparse
from contextlib import nullcontext
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from sim.ares2w_simulation import Ares2wSimulation


def main() -> None:
    parser = argparse.ArgumentParser(description="Ares2w closed-chain MuJoCo control demo")
    parser.add_argument("--mode", choices=("stand", "step", "roll"), default="step")
    parser.add_argument("--vx", type=float, default=0.0, help="Forward body velocity, m/s")
    parser.add_argument("--vy", type=float, default=0.0, help="Leftward body velocity, m/s")
    parser.add_argument("--yaw-rate", type=float, default=0.0, help="Counterclockwise yaw rate, rad/s")
    parser.add_argument("--duration", type=float, default=0.0, help="Simulation seconds (0 runs indefinitely)")
    parser.add_argument("--no-viewer", action="store_true", help="Run without a display")
    args = parser.parse_args()
    if not math.isfinite(args.duration) or args.duration < 0.0:
        parser.error("--duration must be finite and nonnegative")
    if not all(map(math.isfinite, (args.vx, args.vy, args.yaw_rate))):
        parser.error("velocity commands must be finite")

    sim = Ares2wSimulation()
    sim.set_body_velocity(args.vx, args.vy, args.yaw_rate)

    session = nullcontext()
    if not args.no_viewer:
        from mujoco import viewer as mujoco_viewer

        session = mujoco_viewer.launch_passive(sim.model, sim.data)
    dt = sim.model.opt.timestep
    frame_steps = max(1, round(1.0 / (50.0 * dt)))
    times_to_step = math.ceil(args.duration / dt) if args.duration else math.inf
    max_closure = 0.0
    tick = 0

    with session as viewer:
        if viewer is not None:
            with viewer.lock():
                viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid = sim.base_id
                viewer.opt.geomgroup[3] = 0
                viewer.opt.sitegroup[4] = 0
        start = time.monotonic()
        try:
            while tick < times_to_step and (viewer is None or viewer.is_running()):
                sim.step(args.mode)
                tick += 1
                max_closure = max(max_closure, float(np.max(sim.closure_errors())))
                if viewer is not None and tick % frame_steps == 0:
                    viewer.sync()
                    time.sleep(max(0.0, start + sim.data.time - time.monotonic()))
        except KeyboardInterrupt:
            pass

    if viewer is not None:
        # The passive viewer closes asynchronously. Give GLFW time to release the window.
        time.sleep(0.2)

    xyz = sim.data.xpos[sim.base_id]
    rotation = sim.data.xmat[sim.base_id].reshape(3, 3)
    yaw = math.atan2(rotation[1, 0], rotation[0, 0])
    print(f"{args.mode}: t={sim.data.time:.3f} s, body xyz={np.round(xyz, 3)} m, "
          f"yaw={yaw:.3f} rad, max closure error={max_closure * 1000:.2f} mm")


if __name__ == "__main__":
    main()
