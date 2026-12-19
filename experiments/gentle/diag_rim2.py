"""Hull clearance over the basket (with/without a 90 deg wrist turn) and the decel profile on the table."""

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

PORT = int(os.environ.get("SMOKE_PORT", "18769"))
GPU = os.environ.get("SMOKE_GPU", "1")
META = {"suite": "libero_object", "task": 2, "seed": 0, "max_episode_steps": 10000}
KEYS = ("contact", "blocked", "blocked_by", "stopped_short", "hand_force_at_block_n", "drop_if_released_m",
        "descended_m", "shift_m", "steps_used", "fast_steps", "clearance_m", "phase_support_peak_n")


def pick(prim, env, obj, force=1.5):
    prim.reset()
    raw = env.raw_obs()
    o = np.asarray(raw[obj + "_pos"], dtype=float)
    prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0)
    prim.move_to(list(o + [0, 0, 0.02]), gripper=-1.0, step_clip=0.01, tol=0.004)
    prim.grasp(force_n=force)
    return raw, prim._last_obs_eef_pos.astype(float)


def over_basket(prim, raw, eef0, lift=0.22):
    b = np.asarray(raw["basket_1_pos"], dtype=float)
    hi = eef0[2] + lift
    cur = prim._last_obs_eef_pos.astype(float)
    prim.move_to([cur[0], cur[1], hi], gripper=1.0, step_clip=0.01, tol=0.004)
    prim.move_to([b[0], b[1], hi], gripper=1.0, step_clip=0.01, tol=0.004, max_steps=150)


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
        for obj, turn in (("alphabet_soup_1", 0.0), ("alphabet_soup_1", np.pi / 2), ("salad_dressing_1", 0.0)):
            raw, eef0 = pick(prim, env, obj)
            over_basket(prim, raw, eef0)
            if turn:
                print("  rotate", prim.rotate_wrist(delta_yaw=float(turn), gripper=1.0, max_steps=80).get("final_yaw"), flush=True)
            t0 = time.time()
            c = env.place_clearance()
            print(f"\n{obj} turn={turn:.2f} clearance {c} ({(time.time() - t0) * 1e3:.0f} ms)", flush=True)
            env.grip_stats(mark=True)
            t0 = time.time()
            r = prim.place()
            st = env.grip_stats(mark=True)
            print(f"  place ({time.time() - t0:.1f}s)", {k: r.get(k) for k in KEYS}, flush=True)
            print("  after", {k: st.get(k) for k in ("held", "support_n", "support_peak_n", "hand_peak_n")},
                  "success", env.terminated, flush=True)
        for fast, zone in ((4.0, 0.02), (4.0, 0.03), (4.0, 0.04)):
            raw, eef0 = pick(prim, env, "alphabet_soup_1")
            prim.move_to(list(eef0 + [0, 0, 0.08]), gripper=1.0, step_clip=0.01, tol=0.004)
            r = prim.place(fast_mm=fast, slow_zone_m=zone)
            print(f"\nB fast={fast} zone={zone} peak={r['phase_support_peak_n']} steps={r['steps_used']} "
                  f"fast_steps={r['fast_steps']} desc={r['descended_m']} clear={r['clearance_m']}", flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
