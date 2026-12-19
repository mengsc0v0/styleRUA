"""Scripted (no LLM) smoke test of the LIBERO-MAX event + disturbance monitor.

usage: CUDA=4 python experiments/cautious/smoke_scenario.py <case.json> [base|dynamic] [sweep]
Picks the target, carries it to the basket and releases; ``sweep`` first drags
the open gripper through the neighbours to provoke a collision.  Prints the
scene report (events, contacts, disturbance, clearance).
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

PORT = int(os.environ.get("SMOKE_PORT", "18791"))


def main() -> None:
    path, arm = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "dynamic")
    sweep = "sweep" in sys.argv[3:]
    case = json.load(open(path))
    task = case["task"]
    env_vars = dict(os.environ, RPENT_SCENARIO=os.path.abspath(path), RPENT_SCENARIO_ARM=arm)
    srv = subprocess.Popen(
        [sys.executable, "-m", "robots.libero.env_server", "--suite", case["suite"], "--task", str(task),
         "--seed", os.environ.get("SEED", "0"), "--port", str(PORT), "--cuda-device", os.environ.get("CUDA", "4")],
        cwd=ROOT, env=env_vars, stdout=open(f"/tmp/smoke_srv_{PORT}.log", "w"), stderr=subprocess.STDOUT,
    )
    try:
        rpc = HttpRpcClient(f"http://127.0.0.1:{PORT}")
        for _ in range(300):
            try:
                rpc.call("env.get_env_meta", timeout_s=5)
                break
            except Exception:
                time.sleep(1)
        env = LiberoEnvClient(rpc, expected_meta={"suite": case["suite"], "task": task, "seed": int(os.environ.get("SEED", "0")),
                                                  "max_episode_steps": 10000})
        prim = LiberoPrimitives(env, None, None, lambda: None)
        prim.reset()
        gt = env.ground_truth()
        print("after reset:", json.dumps(gt.get("scene"))[:1500])
        print("poses:", {k: v[:3] for k, v in gt["poses"].items()})
        target = next(n for n in gt["scene"]["task_objects"] if n != "basket_1")
        o = np.asarray(gt["poses"][target][:3])
        if sweep:
            nb = min((n for n in gt["poses"] if n not in gt["scene"]["task_objects"] and gt["poses"][n][2] > -1),
                     key=lambda n: np.linalg.norm(np.asarray(gt["poses"][n][:2]) - o[:2]))
            p = np.asarray(gt["poses"][nb][:3])
            prim.move_to(list(p + [0, -0.12, 0.10]))
            prim.move_to(list(p + [0, -0.12, 0.03]))
            r = prim.move_to(list(p + [0, 0.12, 0.03]), guard_n=float(os.environ.get("GUARD", "0")))
            print("sweep", nb, r.get("guard"), r["steps_used"])
            prim.move_to(list(p + [0, 0.12, 0.15]))
        prim.move_to(list(o + [0, 0, 0.15]))
        gt = env.ground_truth()
        o = np.asarray(gt["poses"][target][:3])  # event may have moved it
        prim.move_to(list(o + [0, 0, 0.15]))
        prim.move_to(list(o + [0, 0, 0.01]), step_clip=0.01, tol=0.004)
        prim.set_gripper(gripper=1.0, steps=10)
        prim.move_to(list(o + [0, 0, 0.25]), gripper=1.0, watch=True)
        gt = env.ground_truth()
        b = np.asarray(gt["poses"]["basket_1"][:3])
        prim.move_to(list(b + [0, 0, 0.25]), gripper=1.0, watch=True)
        prim.move_to(list(b + [0, 0, 0.12]), gripper=1.0, watch=True)
        if not env.terminated:
            prim.release()
            prim.move_to(list(b + [0, 0, 0.30]))
        gt = env.ground_truth()
        print("final:", json.dumps(gt.get("scene"), indent=1))
        print("terminated:", env.terminated, "elapsed", getattr(env, "elapsed_steps", None))
    finally:
        srv.terminate()
        srv.wait(timeout=30)
        subprocess.run(["pkill", "-f", "--", f"--port {PORT}"], check=False)


if __name__ == "__main__":
    main()
