"""Why the rays miss the rim, and the impact of each speed profile."""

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

PORT = int(os.environ.get("SMOKE_PORT", "18768"))
GPU = os.environ.get("SMOKE_GPU", "1")
META = {"suite": "libero_object", "task": 2, "seed": 0, "max_episode_steps": 10000}
KEYS = ("contact", "blocked", "blocked_by", "descended_m", "steps_used", "fast_steps", "clearance_m")


def pick(prim, env, obj):
    prim.reset()
    raw = env.raw_obs()
    o = np.asarray(raw[obj + "_pos"], dtype=float)
    prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0)
    prim.move_to(list(o + [0, 0, 0.02]), gripper=-1.0, step_clip=0.01, tol=0.004)
    prim.grasp(force_n=1.5)
    return raw, prim._last_obs_eef_pos.astype(float)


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
        # A. soup into the basket, no seek: what does the gripper hit?
        raw, eef0 = pick(prim, env, "alphabet_soup_1")
        b = np.asarray(raw["basket_1_pos"], dtype=float)
        hi = eef0[2] + 0.22
        cur = prim._last_obs_eef_pos.astype(float)
        prim.move_to([cur[0], cur[1], hi], gripper=1.0, step_clip=0.01, tol=0.004)
        prim.move_to([b[0], b[1], hi], gripper=1.0, step_clip=0.01, tol=0.004, max_steps=150)
        r = prim.place(release=False, seek_m=0.0, fast_mm=0.6, max_drop_m=0.3)
        print("\nA place", {k: r.get(k) for k in KEYS}, flush=True)
        # step back down until the hand touches again, then dump contacts
        for i in range(200):
            a = np.zeros(7, dtype=np.float32); a[2] = -0.002 / 0.05; a[6] = 1.0
            prim._step_env(a)
            hits = [c for c in rpc.call("env.debug_contacts", timeout_s=30)
                    if (str(c["b1"]).startswith("gripper0") or str(c["b2"]).startswith("gripper0"))
                    and "alphabet_soup" not in str(c["b1"]) + str(c["b2"])]
            if hits:
                print(f"  step {i} eef", np.round(prim._last_obs_eef_pos, 4), flush=True)
                for c in hits:
                    print("  contact", c, flush=True)
                break
        else:
            print("  no gripper contact; eef", np.round(prim._last_obs_eef_pos, 4), flush=True)
        print("  clearance now", env.place_clearance(), flush=True)
        # B. table soup: speed profiles
        for fast, zone in ((0.6, 0.02), (4.0, 0.02), (4.0, 0.04), (2.0, 0.03)):
            raw, eef0 = pick(prim, env, "alphabet_soup_1")
            prim.move_to(list(eef0 + [0, 0, 0.08]), gripper=1.0, step_clip=0.01, tol=0.004)
            env.grip_stats(mark=True)
            r = prim.place(fast_mm=fast, slow_zone_m=zone, max_drop_m=0.3)
            st = env.grip_stats(mark=True)
            print(f"\nB fast={fast} zone={zone} peak={r['phase_support_peak_n']} steps={r['steps_used']} "
                  f"fast_steps={r['fast_steps']} desc={r['descended_m']} clear={r['clearance_m']['object']}", flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
