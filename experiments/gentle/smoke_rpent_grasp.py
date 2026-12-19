"""End-to-end smoke test of RPent's grip-force RPCs (env_server -> worker)."""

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

PORT = int(os.environ.get("SMOKE_PORT", "18765"))
META = {"suite": "libero_object", "task": 2, "seed": 0, "max_episode_steps": 10000}
OBJ = "alphabet_soup_1_pos"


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
        for force in (1.0, 3.0, 8.0):
            prim.reset()
            st = env.grip_stats(mark=True)
            assert st["mode"] == "stock", st
            o = np.asarray(env.raw_obs()[OBJ], dtype=float)
            prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0)
            prim.move_to(list(o + [0, 0, 0.02]), gripper=-1.0, step_clip=0.01, tol=0.004)
            env.grip_stats(mark=True)
            g = prim.grasp(force_n=force)
            gs = env.grip_stats(mark=True)
            eef = prim._last_obs_eef_pos.astype(float)
            prim.move_to(list(eef + [0, 0, 0.10]), gripper=1.0, step_clip=0.01, tol=0.004)
            ls = env.grip_stats(mark=True)
            dz = float(env.raw_obs()[OBJ][2] - o[2])
            rel = prim.release()
            rs = env.grip_stats(mark=True)
            print(
                f"F={force:4.1f} grasp: contact@{g['contact_step']} settled={g['settled']} "
                f"steps={g['steps_used']} lr={g['force_lr']} peak={gs['peak_n']} | "
                f"lift: lr={ls['force_n']} peak={ls['peak_n']} obj_dz={dz:.3f} | "
                f"after release: mode={rs['mode']} lr={rs['force_n']} opening={rs.get('opening_m')}",
                flush=True,
            )
        env.grip_set_force(2.0)
        prim.reset()
        print("after reset:", env.grip_stats()["mode"])
        try:
            env.grip_set_force(50.0)
        except Exception as exc:  # validation must reject without killing the worker
            print("reject ok:", type(exc).__name__, str(exc)[:80])
        print("worker alive:", env.grip_stats()["mode"])
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
