"""Smoke test of the worker's slip / support-impact telemetry via env_server."""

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

PORT = int(os.environ.get("SMOKE_PORT", "18766"))
META = {"suite": "libero_object", "task": 2, "seed": 0, "max_episode_steps": 10000}
OBJ = "alphabet_soup_1_pos"
KEYS = ("held_start", "held", "slip_mm", "object", "support_n", "support_peak_n", "weight_n")


def show(tag, st):
    print(f"  {tag:8s}", {k: st.get(k) for k in KEYS}, "F", st["force_n"], flush=True)


def main() -> None:
    srv = subprocess.Popen(
        [sys.executable, "-m", "robots.libero.env_server", "--suite", "libero_object",
         "--task", "2", "--seed", "0", "--port", str(PORT), "--cuda-device", "1"],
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
        for force, drop in ((0.05, 0.0), (0.2, 0.0), (1.0, 0.0), (3.0, 0.0), (3.0, 0.05)):
            print(f"F={force} drop={drop}", flush=True)
            prim.reset()
            env.grip_stats(mark=True)
            o = np.asarray(env.raw_obs()[OBJ], dtype=float)
            prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0)
            prim.move_to(list(o + [0, 0, 0.02]), gripper=-1.0, step_clip=0.01, tol=0.004)
            env.grip_stats(mark=True)
            prim.grasp(force_n=force)
            show("grasp", env.grip_stats(mark=True))
            eef0 = prim._last_obs_eef_pos.astype(float)
            prim.move_to(list(eef0 + [0, 0, 0.02]), gripper=1.0, step_clip=0.005, tol=0.003)
            show("probe2cm", env.grip_stats(mark=True))
            prim.move_to(list(eef0 + [0, 0, 0.08]), gripper=1.0, step_clip=0.01, tol=0.004)
            show("lift8cm", env.grip_stats(mark=True))
            prim.move_to(list(eef0 + [0, 0, 0.002 + drop]), gripper=1.0, step_clip=0.005, tol=0.003)
            show("lower", env.grip_stats(mark=True))
            prim.release()
            show("release", env.grip_stats(mark=True))
            prim.move_to(list(eef0 + [0, 0, 0.08]), gripper=-1.0, step_clip=0.01, tol=0.004)
            show("retreat", env.grip_stats(mark=True))
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
