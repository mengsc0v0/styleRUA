"""Swift calibration: how fast can a held object be lifted and carried before it slips?

Scripted (no LLM), straight on the RPent primitives: per object and grip
(stock close or grasp force), lift with ``watch`` and carry 25 cm at several
speed caps / accelerations; report steps, peak travel per step, slip, lost.
usage: CUDA=4 python experiments/swift/calib_speed.py [task ...]   (libero_object, seed 0)
"""

from __future__ import annotations

import json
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

PORT = int(os.environ.get("SMOKE_PORT", "18781"))
TARGETS = {0: "alphabet_soup_1", 1: "cream_cheese_1", 2: "salad_dressing_1", 3: "bbq_sauce_1",
           4: "ketchup_1", 5: "tomato_sauce_1", 6: "butter_1", 7: "milk_1", 8: "chocolate_pudding_1",
           9: "orange_juice_1"}
PROFILES = [("baseline", 0.012, 0.0), ("v25", 0.025, 0.0), ("v50", 0.05, 0.0), ("v50a8", 0.05, 8.0)]
GRIPS = [("stock", None)] + [(f"f{f:g}", f) for f in map(float, os.environ.get("FORCES", "2").split(","))]


def episode(prim, env, obj, grip, clip, accel):
    prim.reset()
    o = np.asarray(env.raw_obs()[f"{obj}_pos"], dtype=float)
    prim.move_to(list(o + [0, 0, 0.15]), gripper=-1.0)
    prim.move_to(list(o + [0, 0, 0.01]), gripper=-1.0, step_clip=0.01, tol=0.004)
    env.grip_stats(mark=True)
    if grip is None:
        prim.set_gripper(gripper=1.0, steps=10)
    else:
        prim.grasp(force_n=grip)
    env.grip_stats(mark=True)
    up = prim.move_to(list(o + [0, 0, 0.20]), gripper=1.0, step_clip=clip, accel_mm=accel,
                      watch=True, tol=0.01)
    st_up = env.grip_stats(mark=True)
    goal = o + [0.0, 0.25 if o[1] < 0.05 else -0.25, 0.20]
    carry = prim.move_to(list(goal), gripper=1.0, step_clip=clip, accel_mm=accel, watch=True, tol=0.01,
                         max_steps=120)
    st = env.grip_stats(mark=True)
    w = carry.get("watch") or {}
    return {
        "lift_steps": up["steps_used"], "lift_slip": st_up.get("slip_mm"), "lifted_at": (up.get("watch") or {}).get("lifted_at_step"),
        "carry_steps": carry["steps_used"], "carry_dist": carry["final_dist_m"],
        "peak_mm": carry["peak_step_mm"], "real_peak_mm": max(st.get("step_mm") or [0]),
        "slip": st.get("slip_mm"), "slowdowns": w.get("slowdowns"), "lost": w.get("lost"),
        "held_end": st.get("held"), "weight": st.get("weight_n"),
    }


def main() -> None:
    tasks = [int(t) for t in sys.argv[1:]] or [0, 2, 4, 7]
    out = []
    for task in tasks:
        srv = subprocess.Popen(
            [sys.executable, "-m", "robots.libero.env_server", "--suite", "libero_object", "--task", str(task),
             "--seed", "0", "--port", str(PORT), "--cuda-device", os.environ.get("CUDA", "4")],
            cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        try:
            rpc = HttpRpcClient(f"http://127.0.0.1:{PORT}")
            for _ in range(300):
                try:
                    rpc.call("env.get_env_meta", timeout_s=5)
                    break
                except Exception:
                    time.sleep(1)
            env = LiberoEnvClient(rpc, expected_meta={"suite": "libero_object", "task": task, "seed": 0,
                                                       "max_episode_steps": 10000})
            prim = LiberoPrimitives(env, None, None, lambda: None)
            prim.reset()
            obj = next(k[:-4] for k in env.raw_obs() if k.endswith("_pos") and k[:-4] == TARGETS.get(task))
            for gname, grip in GRIPS:
                for pname, clip, accel in PROFILES:
                    try:
                        r = episode(prim, env, obj, grip, clip, accel)
                    except AssertionError as exc:  # episode latched success / truncated
                        r = {"error": str(exc)[:80]}
                    row = {"task": task, "object": obj, "grip": gname, "profile": pname, **r}
                    print(json.dumps(row), flush=True)
                    out.append(row)
        finally:
            srv.terminate()
            srv.wait(timeout=30)
            subprocess.run(["pkill", "-f", f"--port {PORT}"], check=False)
    os.makedirs("runs/swift_calib", exist_ok=True)
    with open(f"runs/swift_calib/speed_{PORT}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in out)


if __name__ == "__main__":
    main()
