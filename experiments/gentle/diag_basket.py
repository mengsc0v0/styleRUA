"""Trace the per-step support force during place() into the basket."""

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
META = {"suite": "libero_object", "task": 2, "seed": 0, "max_episode_steps": 10000}
OBJ = os.environ.get("DIAG_OBJ", "salad_dressing_1")


def tilt_deg(q) -> float:
    q = np.asarray(q, dtype=float)
    x, y, z, w = q
    zz = 1 - 2 * (x * x + y * y)  # z component of the body z-axis
    return float(np.degrees(np.arccos(np.clip(zz, -1, 1))))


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
        prim.reset()
        raw = env.raw_obs()
        o = np.asarray(raw[OBJ + "_pos"], dtype=float)
        b = np.asarray(raw["basket_1_pos"], dtype=float)
        print("obj0", o.round(3), "basket", b.round(3), flush=True)
        prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0)
        prim.move_to(list(o + [0, 0, 0.02]), gripper=-1.0, step_clip=0.01, tol=0.004)
        prim.grasp(force_n=1.0)
        eef0 = prim._last_obs_eef_pos.astype(float)
        hi = eef0[2] + 0.22
        prim.move_to(list(eef0 + [0, 0, 0.08]), gripper=1.0, step_clip=0.01, tol=0.004)
        prim.move_to([eef0[0], eef0[1], hi], gripper=1.0, step_clip=0.01, tol=0.004)
        prim.move_to([b[0], b[1], hi], gripper=1.0, step_clip=0.01, tol=0.004, max_steps=150)
        env.grip_stats(mark=True)

        trace = []
        impact = []
        orig = prim._step_env

        def step(action):
            out = orig(action)
            st = env.grip_stats(mark=True)
            r = env.raw_obs()
            trace.append((float(prim._last_obs_eef_pos[2]), float(action[2]), float(action[6]),
                          float(st.get("support_n") or 0), float(st.get("support_peak_n") or 0),
                          np.asarray(r[OBJ + "_pos"], dtype=float).round(4).tolist(),
                          round(tilt_deg(r[OBJ + "_quat"]), 1),
                          np.asarray(r["basket_1_pos"], dtype=float).round(4).tolist()))
            if not impact and trace[-1][4] > 1.0:
                impact.append(len(trace) - 1)
                impact.extend(rpc.call("env.debug_contacts", timeout_s=30))
            return out

        prim._step_env = step
        r = prim.place(max_drop_m=0.3)
        print("place", {k: r.get(k) for k in ("contact", "descended_m", "support_at_contact_n",
              "phase_support_peak_n", "steps_used")}, flush=True)
        peaks = [i for i, t in enumerate(trace) if t[4] > 0.3]
        first = max(0, (peaks[0] if peaks else len(trace)) - 15)
        if not peaks:
            first = max(0, len(trace) - 60)
        for i in range(0, len(trace), 100):
            print("coarse", i, trace[i], flush=True)
        for i in range(first, min(len(trace), first + 30)):
            print(i, trace[i], flush=True)
        if impact:
            print("impact step", impact[0], flush=True)
            for c in impact[1:]:
                if "table" in (c["b1"] or "") and "table" in (c["b2"] or ""):
                    continue
                print("impact contact", c, flush=True)
        for c in rpc.call("env.debug_contacts", timeout_s=30):
            if "table" in (c["b1"] or "") and "table" in (c["b2"] or ""):
                continue
            print("contact", c, flush=True)
        print("success", env.terminated, flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
