"""Basket place from a reachable height: the gripper-first stop-short path."""

from __future__ import annotations

import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(__file__))
import diag_rim2 as D  # noqa: E402


def main() -> None:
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
        for obj in ("alphabet_soup_1", "salad_dressing_1"):
            raw, eef0 = D.pick(prim, env, obj)
            print(obj, "held", env.grip_stats().get("held"), flush=True)
            D.over_basket(prim, raw, eef0, lift=0.14)
            env.grip_stats(mark=True)
            r = prim.place()
            st = env.grip_stats(mark=True)
            print("RES", obj, {k: r.get(k) for k in D.KEYS}, flush=True)
            print("RES after", {k: st.get(k) for k in ("held", "support_peak_n", "hand_peak_n")},
                  "success", env.terminated, flush=True)
            if r.get("blocked") and (r.get("drop_if_released_m") or 1) < 0.05:
                rr = prim.release() if hasattr(prim, "release") else None
                st = env.grip_stats(mark=True)
                print("RES release", {k: st.get(k) for k in ("held", "support_peak_n")}, "success", env.terminated, flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
