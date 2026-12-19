"""Check the landing prediction (``place_clearance()[..]["landing"]``) and
``place(guard_tip=True)``: hold the cream cheese over the basket centre and
over its rim (libero_10 task 1), then place where it is predicted stable."""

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
GPU = os.environ.get("DIAG_GPU", "4")
META = {"suite": "libero_10", "task": 1, "seed": 0, "max_episode_steps": 10000}
OBJ = os.environ.get("DIAG_OBJ", "cream_cheese_1")


def main() -> None:
    srv = subprocess.Popen(
        [sys.executable, "-m", "robots.libero.env_server", "--suite", "libero_10",
         "--task", "1", "--seed", "0", "--port", str(PORT), "--cuda-device", GPU],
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
        gt = env.ground_truth()["poses"]
        o = np.asarray(gt[OBJ][:3], dtype=float)
        c = np.asarray(gt["basket_1_contain_region"][:3], dtype=float)
        print("obj", o.round(3), "basket region", c.round(3), flush=True)
        for yaw in (np.pi / 2, 0.0):
            prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0, target_yaw=yaw)
            m = prim.move_to(list(o + [0, 0, -0.002]), gripper=-1.0, step_clip=0.01, tol=0.003)
            g = prim.grasp(force_n=15.0, max_steps=65, approach_mm=1.5, build_mm=0.8)
            print("yaw", yaw, "reached", m.get("final_eef_pos"), "grasp", g.get("contact"), flush=True)
            if g.get("contact"):
                break
            prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0)
        st = env.grip_stats()
        print("held", st.get("held"), "in_hand", st.get("in_hand_m"), "tilt", st.get("tilt_deg"), flush=True)
        eef = prim._last_obs_eef_pos.astype(float)
        off = np.asarray(st["in_hand_m"][:2])
        hi = c[2] + 0.17
        print("force", st.get("force_n"), flush=True)
        r = prim.move_to([eef[0], eef[1], hi], gripper=1.0, step_clip=0.01, tol=0.004)
        st = env.grip_stats()
        print("lift", r.get("final_eef_pos"), "held", st.get("held"), "force", st.get("force_n"), flush=True)
        aim = c[:2] - off
        r = prim.move_to([aim[0], aim[1], hi], gripper=1.0, step_clip=0.005, tol=0.002, max_steps=250)
        st = env.grip_stats()
        print("at centre", r.get("final_eef_pos"), "held", st.get("held"), st.get("force_n"), flush=True)
        cur = prim._last_obs_eef_pos[:2]
        base = aim - cur
        grid = [(a, b) for a in (0, 3, 5, 7, 9) for b in (0, 3, 6)]
        rows = [[float(base[0] + a / 100), float(base[1] + b / 100)] for a, b in grid]
        for r, (dx, dy) in zip(env.place_clearance(rows), grid):
            print(f"off cm ({dx},{dy})", "obj_m", r["object_m"], r["object_on"], "hand_m", r["hand_m"],
                  r["hand_on"], "landing", r["landing"], flush=True)
        st = env.grip_stats()
        print("after clearance held", st.get("held"), st.get("force_n"), flush=True)
        # over the rim: the guard must refuse without moving
        rim = aim + [0.07, 0.0]
        r = prim.move_to([rim[0], rim[1], hi], gripper=1.0, step_clip=0.005, tol=0.002, max_steps=250)
        st = env.grip_stats()
        print("at rim", r.get("final_eef_pos"), "held", st.get("held"), st.get("force_n"), flush=True)
        pv = prim.place(preview=True, max_drop_m=0.2)
        print("rim preview", {k: pv.get(k) for k in ("preview", "hand_first", "hand_on", "tip_risk", "landing", "clearance_m", "steps_used")}, flush=True)
        p = prim.place(seek_m=0.0, guard_tip=True, max_drop_m=0.2)
        print("rim place", p, flush=True)
        prim.move_to([aim[0], aim[1], hi], gripper=1.0, step_clip=0.005, tol=0.002, max_steps=250)
        pv = prim.place(preview=True, max_drop_m=0.2)
        print("centre preview", {k: pv.get(k) for k in ("preview", "hand_first", "hand_on", "tip_risk", "landing", "clearance_m", "steps_used")}, flush=True)
        rw = prim.rotate_wrist(delta_yaw=float(np.pi / 2), gripper=1.0)
        prim.move_to([aim[0], aim[1], hi], gripper=1.0, step_clip=0.005, tol=0.002, max_steps=250)
        st = prim.grip_state() if hasattr(prim, "grip_state") else {}
        pv = prim.place(preview=True, max_drop_m=0.2)
        print("rot preview", rw.get("final_yaw", rw.get("reached")), st.get("held"),
              {k: pv.get(k) for k in ("preview", "hand_first", "hand_on", "tip_risk", "landing", "clearance_m", "steps_used")}, flush=True)
        p = prim.place(seek_m=0.0, guard_tip=True, max_drop_m=0.2)
        print("centre place", {k: p.get(k) for k in ("tip_risk", "landing", "contact", "released", "blocked",
                                                     "blocked_by", "drop_if_released_m")}, flush=True)
        gt = env.ground_truth()["poses"]
        print("final obj", np.round(gt[OBJ], 4), "terminated", env.terminated, flush=True)
    finally:
        srv.terminate()
        srv.wait(timeout=30)


if __name__ == "__main__":
    main()
