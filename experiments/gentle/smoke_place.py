"""Smoke test of the guarded ``place`` primitive via env_server (table and basket)."""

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
KEYS = ("held", "slip_mm", "support_n", "support_peak_n", "weight_n")
# (object, force, place speed mm/step, basket offset (dx, dy) m or None = table)
CASES = [
    ("alphabet_soup_1", 1.5, 0.6, (0.0, 0.0)),
    ("alphabet_soup_1", 1.5, 0.6, (0.0, 0.02)),  # a finger over the rim: needs a shift
    ("salad_dressing_1", 1.5, 0.6, (0.0, 0.0)),
    ("alphabet_soup_1", 1.5, 0.6, None),
]


def main() -> None:
    srv = subprocess.Popen(
        [sys.executable, "-m", "robots.libero.env_server", "--suite", "libero_object",
         "--task", "2", "--seed", "0", "--port", str(PORT), "--cuda-device", os.environ.get("SMOKE_GPU", "1")],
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
        for obj, force, speed, basket in CASES:
            print(f"\n{obj} F={force} speed={speed} basket={basket}", flush=True)
            prim.reset()
            raw = env.raw_obs()
            o = np.asarray(raw[obj + "_pos"], dtype=float)
            prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0)
            prim.move_to(list(o + [0, 0, 0.02]), gripper=-1.0, step_clip=0.01, tol=0.004)
            env.grip_stats(mark=True)
            prim.grasp(force_n=force)
            env.grip_stats(mark=True)
            eef0 = prim._last_obs_eef_pos.astype(float)
            prim.move_to(list(eef0 + [0, 0, 0.08]), gripper=1.0, step_clip=0.01, tol=0.004)
            st = env.grip_stats(mark=True)
            print("  lifted", {k: st.get(k) for k in KEYS}, flush=True)
            if basket is not None:
                b = np.asarray(raw["basket_1_pos"], dtype=float) + [basket[0], basket[1], 0.0]
                hi = eef0[2] + 0.22
                cur = prim._last_obs_eef_pos.astype(float)
                prim.move_to([cur[0], cur[1], hi], gripper=1.0, step_clip=0.01, tol=0.004)
                prim.move_to([b[0], b[1], hi], gripper=1.0, step_clip=0.01, tol=0.004, max_steps=150)
                st = env.grip_stats(mark=True)
                print("  carried", {k: st.get(k) for k in KEYS}, flush=True)
            t0 = time.time()
            r = prim.place(speed_mm=speed, max_drop_m=0.3)
            print(f"  place wall {time.time() - t0:.1f}s", flush=True)
            st = env.grip_stats(mark=True)
            print("  place", {k: r.get(k) for k in ("error", "contact", "dropped", "blocked", "blocked_by", "hand_force_at_block_n", "descended_m",
                  "support_at_contact_n", "released", "phase_support_peak_n", "steps_used", "final_eef_pos",
                  "drop_if_released_m", "shift_m", "clearance_m", "fast_steps")}, flush=True)
            print("  grip ", {k: st.get(k) for k in KEYS}, "F", st["force_n"],
                  "success", env.terminated, flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
