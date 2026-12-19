"""Transport-speed probe (libero_object_swap task 2, salad dressing -> basket).

Frozen waypoints of examples/replay_object_swap_t2_s0.py (a plumbing script,
used here only as a controlled motion).  The only manipulated variable is the
``step_clip`` of the three loaded transport moves.  Measured: real hand speed
and time over that segment, slip of the carried bottle relative to the hand,
wall time vs simulated time, and whether the task still succeeds.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from scenario import DT, _safe, _speed

CFG = {"carry_clip": 0.012, "carry_max_steps": 300}


def run(s: Any, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    c = dict(CFG)
    c.update(cfg or {})
    robo, probe = s.robo, s.probe
    names = list(s.card.object_names)
    bottle = next(n for n in names if "salad" in n)
    basket = next(n for n in names if "basket" in n)
    truth0 = probe.poses(names)["poses"]
    probe.start(names)
    log: dict[str, Any] = {"bottle": bottle, "basket": basket, "cfg": c, "calls": [], "wall": {}}

    def rec(label: str, res: Any) -> None:
        log["calls"].append({"label": label, "result": repr(res)})

    def timed(label: str):
        class _T:
            def __enter__(self_):
                probe.mark(label)
                self_.t0 = time.perf_counter()

            def __exit__(self_, *a):
                log["wall"][label] = time.perf_counter() - self_.t0

        return _T()

    with timed("approach"):
        rec("a1", _safe(robo.move_to, [-0.03, 0.22, 0.32], step_clip=0.02))
        rec("a2", _safe(robo.move_to, [-0.13, 0.06, 0.30], step_clip=0.02))
        rec("a3", _safe(robo.move_to, [-0.188, -0.072, 0.30], step_clip=0.012))
    with timed("pick"):
        rec("pick", _safe(robo.pi0_pick, "pick up the salad dressing", max_chunks=8,
                          lift_thresh=0.08, gripper_closed_thresh=0.06))
        rec("grip", _safe(robo.set_gripper, robo.CLOSE, steps=8))
    carry = dict(gripper=robo.CLOSE, step_clip=c["carry_clip"], max_steps=c["carry_max_steps"])
    with timed("carry"):
        rec("c1", _safe(robo.move_to, [-0.195, -0.082, 0.30], **carry))
        rec("c2", _safe(robo.move_to, [-0.12, 0.10, 0.30], **carry))
        rec("c3", _safe(robo.move_to, [0.003, 0.263, 0.30], tol=0.006, **carry))
    with timed("release"):
        rec("release", _safe(robo.release, max_steps=30))
    probe.mark("end")
    probe.stop()
    data = probe.read()
    log["success"] = s.solved()
    return {"log": log, "truth0": truth0, "truth1": probe.poses(names)["poses"], "data": data}


def summarize(out: dict[str, Any]) -> dict[str, Any]:
    d, log = out["data"], out["log"]
    bottle, basket = log["bottle"], log["basket"]
    sub, t = d["sub"], d["t"]
    marks = d["markers"]
    res: dict[str, Any] = {"success": log["success"], "carry_clip": log["cfg"]["carry_clip"],
                           "n_substeps": int(len(sub)), "sim_total_s": float(t[-1] - t[0]),
                           "wall_s_by_phase": log["wall"]}
    phases = {}
    for i, (label, s0, _t0) in enumerate(marks[:-1]):
        s1 = marks[i + 1][1]
        m = (sub > s0) & (sub <= s1)
        if m.sum() < 30:
            continue
        hand = d["hand"][m]
        sp = _speed(hand)
        rel = d["pos"][bottle][m] - hand if bottle in d["pos"] else None
        phases[label] = {
            "sim_time_s": float(t[m][-1] - t[m][0]),
            "hand_path_m": float(np.linalg.norm(np.diff(hand, axis=0), axis=1).sum()),
            "hand_speed_mean": float(sp.mean()),
            "hand_speed_p95": float(np.quantile(sp, 0.95)),
            "hand_speed_max": float(sp.max()),
            "bottle_slip_m": float(np.linalg.norm(rel - rel[0], axis=1).max()) if rel is not None else None,
        }
    res["phases"] = phases
    nb = {}
    for name, arr in d["pos"].items():
        if name in (bottle, basket):
            continue
        nb[name] = float(np.linalg.norm(arr - arr[0], axis=1).max())
    res["other_objects_max_disp_m"] = nb
    b1 = np.array(out["truth1"][bottle]["pos"])
    k1 = np.array(out["truth1"][basket]["pos"])
    res["bottle_to_basket_xy_m"] = float(np.linalg.norm(b1[:2] - k1[:2]))
    res["bottle_final_z"] = float(b1[2])
    res["calls"] = log["calls"]
    return res
