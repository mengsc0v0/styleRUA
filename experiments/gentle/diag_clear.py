"""Downward clearance of the held object vs the gripper over the basket (place_clearance)."""

from __future__ import annotations

import os
import subprocess
import sys
import time

import numpy as np

ROOT = os.environ["RPENT_ROOT"]
sys.path.insert(0, ROOT)

from robots.libero.env_client import LiberoEnvClient  # noqa: E402
from robots.libero.tools import LiberoPrimitives  # noqa: E402
from rpent.utils.rpc.http_rpc import HttpRpcClient  # noqa: E402

PORT = int(os.environ.get("SMOKE_PORT", "18767"))
GPU = os.environ.get("SMOKE_GPU", "1")
META = {"suite": "libero_object", "task": 2, "seed": 0, "max_episode_steps": 10000}


def main() -> None:
    srv = subprocess.Popen(
        [sys.executable, "-m", "robots.libero.env_server", "--suite", "libero_object",
         "--task", "2", "--seed", "0", "--port", str(PORT), "--cuda-device", GPU],
        cwd=ROOT,
    )
    try:
        rpc = HttpRpcClient(f"http://127.0.0.1:{PORT}")
        for _ in range(240):
            try:
                rpc.call("env.get_env_meta", timeout_s=5)
                break
            except Exception:
                time.sleep(1)
        env = LiberoEnvClient(rpc, expected_meta=META)
        prim = LiberoPrimitives(env, None, None, lambda: None)
        for obj in ("alphabet_soup_1", "salad_dressing_1"):
            prim.reset()
            raw = env.raw_obs()
            o = np.asarray(raw[obj + "_pos"], dtype=float)
            b = np.asarray(raw["basket_1_pos"], dtype=float)
            prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0)
            prim.move_to(list(o + [0, 0, 0.02]), gripper=-1.0, step_clip=0.01, tol=0.004)
            prim.grasp(force_n=1.5)
            eef0 = prim._last_obs_eef_pos.astype(float)
            t0 = time.time(); c = env.place_clearance(); dt = time.time() - t0
            print(f"\n{obj} on table: {c}  ({dt*1e3:.0f} ms)", flush=True)
            prim.move_to(list(eef0 + [0, 0, 0.08]), gripper=1.0, step_clip=0.01, tol=0.004)
            hi = eef0[2] + 0.22
            cur = prim._last_obs_eef_pos.astype(float)
            prim.move_to([cur[0], cur[1], hi], gripper=1.0, step_clip=0.01, tol=0.004)
            prim.move_to([b[0], b[1], hi], gripper=1.0, step_clip=0.01, tol=0.004, max_steps=150)
            e = prim._last_obs_eef_pos
            print(f"  basket {b.round(4)} eef {np.round(e, 4)}", flush=True)
            print("  over basket:", env.place_clearance(), flush=True)
            for dx, dy in ((0.02, 0), (-0.02, 0), (0, 0.02), (0, -0.02)):
                prim.move_to([b[0] + dx, b[1] + dy, hi], gripper=1.0, step_clip=0.01, tol=0.003)
                print(f"  offset {dx:+.2f},{dy:+.2f}:", env.place_clearance(), flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
