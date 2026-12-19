"""Why clearance is None after a wrist turn; and per-step z/command during a table place."""

from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import diag_rim2 as D  # noqa: E402


def main() -> None:
    import subprocess
    import time
    srv = subprocess.Popen(
        [sys.executable, "-m", "robots.libero.env_server", "--suite", "libero_object",
         "--task", "2", "--seed", "0", "--port", str(D.PORT), "--cuda-device", D.GPU], cwd=D.ROOT)
    try:
        rpc = D.HttpRpcClient(f"http://127.0.0.1:{D.PORT}")
        for _ in range(240):
            try:
                rpc.call("env.get_env_meta", timeout_s=5)
                break
            except Exception:
                time.sleep(1)
        env = D.LiberoEnvClient(rpc, expected_meta=D.META)
        prim = D.LiberoPrimitives(env, None, None, lambda: None)
        raw, eef0 = D.pick(prim, env, "alphabet_soup_1")
        D.over_basket(prim, raw, eef0, lift=0.12)
        b = np.asarray(env.raw_obs()["basket_1_pos"], dtype=float)
        for turn in (0.0, np.pi / 4, np.pi / 4):
            if turn:
                print("rotate", prim.rotate_wrist(delta_yaw=float(turn), gripper=1.0, max_steps=80), flush=True)
            raw = env.raw_obs()
            print("eef", prim._last_obs_eef_pos.round(3), "obj", np.asarray(raw["alphabet_soup_1_pos"]).round(3),
                  "basket", b.round(3), "quat", np.asarray(raw.get("robot0_eef_quat", [])).round(3), flush=True)
            print("clear", env.place_clearance([[0, 0], [0.01, 0], [0, 0.01]]), flush=True)
        # per-step trace of a table place
        raw, eef0 = D.pick(prim, env, "alphabet_soup_1")
        prim.move_to(list(eef0 + [0, 0, 0.08]), gripper=1.0, step_clip=0.01, tol=0.004)
        trace = []
        orig = prim._step_env

        def rec(action):
            z0 = float(prim._last_obs_eef_pos[2])
            out = orig(action)
            st = env.grip_stats()
            trace.append((round(z0, 4), round(float(action[2]), 3), round(float(st.get("support_n") or 0), 2)))
            return out
        prim._step_env = rec
        r = prim.place(release=False)
        prim._step_env = orig
        print("place", {k: r.get(k) for k in D.KEYS}, flush=True)
        zs = [t[0] for t in trace]
        for i, t in enumerate(trace[:150]):
            dz = zs[i + 1] - zs[i] if i + 1 < len(zs) else 0
            print(i, t, round(dz * 1000, 2), flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
