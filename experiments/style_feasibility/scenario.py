"""Scripted bowl-to-plate episode on libero_spatial_swap task 0, with measurement.

The agent-facing calls are PyRUA-Lean's own ``robo`` primitives; the probe only
records.  Positions come from ``robo.state()`` (what the agent sees as eef) and
from the probe's ground truth (experimenter-only), never mixed up in the
metrics: truth is used to *measure*, and here also to choose waypoints so the
baseline does not depend on perception quality.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

DT = 0.002  # model timestep (s), confirmed by probe.info()

DEFAULT_CFG: dict[str, Any] = {
    "approach_z": 1.14,
    "carry_z": 1.136,
    "carry_clip": 0.014,
    "descend_clip": 0.014,
    "place_bowl_dz": 0.02,  # bowl body height above the plate body at release
    "release_steps": 35,
    "pick_max_chunks": 12,
    "pick_instruction": "pick up the black bowl between the plate and the ramekin",
}


def pick_target_bowl(poses: dict, plate: str, ramekin: str) -> str:
    """The bowl nearest the plate-ramekin midpoint (the task's 'between')."""
    mid = (np.array(poses[plate]["pos"][:2]) + np.array(poses[ramekin]["pos"][:2])) / 2
    bowls = [k for k in poses if "bowl" in k]
    return min(bowls, key=lambda b: float(np.linalg.norm(np.array(poses[b]["pos"][:2]) - mid)))


def _safe(fn, *a, **k):
    from pyrualean._backend import EpisodeFinished

    try:
        return fn(*a, **k)
    except EpisodeFinished:
        return None


def run(s: Any, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one episode on an open Session ``s``; return truth, log and probe data."""
    c = dict(DEFAULT_CFG)
    c.update(cfg or {})
    robo, probe = s.robo, s.probe
    names = list(s.card.object_names)
    plate = next(n for n in names if n.startswith("plate"))
    ramekin = next(n for n in names if "ramekin" in n)
    truth0 = probe.poses(names)["poses"]
    bowl = pick_target_bowl(truth0, plate, ramekin)
    probe.start(names)
    log: dict[str, Any] = {"bowl": bowl, "plate": plate, "ramekin": ramekin, "cfg": c, "calls": []}

    def rec(label: str, res: Any) -> None:
        log["calls"].append({"label": label, "result": repr(res)})

    def mark(label: str) -> None:
        probe.mark(label)

    b0 = np.array(truth0[bowl]["pos"])
    mark("approach")
    rec("approach", _safe(robo.move_to, [b0[0], b0[1], c["approach_z"]], tol=0.008, step_clip=0.02))
    mark("pick")
    rec(
        "pick",
        _safe(
            robo.pi0_pick,
            c["pick_instruction"],
            max_chunks=c["pick_max_chunks"],
            descent_thresh=0.075,
            gripper_open_thresh=0.008,
        ),
    )
    mark("lift")
    rec("grip", _safe(robo.set_gripper, 1, steps=8))
    eef = np.array(robo.state().eef_pos)
    bowl_after_pick = np.array(probe.poses([bowl])["poses"][bowl]["pos"])
    offset = eef - bowl_after_pick  # eef relative to the bowl body while held
    log["grasp_offset"] = offset.tolist()
    log["bowl_after_pick"] = bowl_after_pick.tolist()
    rec("lift", _safe(robo.move_to, [eef[0], eef[1], c["carry_z"]], gripper=1, step_clip=c["carry_clip"], tol=0.006))

    plate_xyz = np.array(truth0[plate]["pos"])
    mark("carry")
    tgt_xy = plate_xyz[:2] + offset[:2]
    rec(
        "carry",
        _safe(robo.move_to, [tgt_xy[0], tgt_xy[1], c["carry_z"]], gripper=1, step_clip=c["carry_clip"], tol=0.006, max_steps=120),
    )
    mark("descend")
    tgt_z = plate_xyz[2] + c["place_bowl_dz"] + offset[2]
    rec(
        "descend",
        _safe(robo.move_to, [tgt_xy[0], tgt_xy[1], tgt_z], gripper=1, step_clip=c["descend_clip"], tol=0.006, max_steps=120),
    )
    mark("release")
    rec("release", _safe(robo.release, max_steps=c["release_steps"]))
    mark("end")
    probe.stop()
    data = probe.read()
    truth1 = probe.poses(names)["poses"]
    log["success"] = s.solved()
    return {"log": log, "truth0": truth0, "truth1": truth1, "data": data}


# --------------------------------------------------------------------------
# analysis
# --------------------------------------------------------------------------


def _quat_angle(q0: np.ndarray, q1: np.ndarray) -> float:
    d = abs(float(np.dot(q0, q1)))
    return 2 * math.acos(min(1.0, d))


def _speed(pos: np.ndarray, win: int = 25) -> np.ndarray:
    """Speed (m/s) from positions over a ``win``-substep window (= one control step)."""
    if len(pos) <= win:
        return np.zeros(0)
    return np.linalg.norm(pos[win:] - pos[:-win], axis=1) / (win * DT)


def summarize(out: dict[str, Any]) -> dict[str, Any]:
    d, log = out["data"], out["log"]
    bowl, plate, ram = log["bowl"], log["plate"], log["ramekin"]
    sub = d["sub"]
    t = d["t"]
    marks = d["markers"]  # (label, sub, t)
    res: dict[str, Any] = {"success": log["success"], "bowl": bowl, "n_substeps": int(len(sub))}

    phases = {}
    for i, (label, s0, t0) in enumerate(marks[:-1]):
        s1 = marks[i + 1][1]
        m = (sub > s0) & (sub <= s1)
        if m.sum() < 2:
            phases[label] = {"substeps": int(m.sum())}
            continue
        hand = d["hand"][m]
        sp = _speed(hand)
        rel = None
        if bowl in d["pos"]:
            rel = d["pos"][bowl][m] - hand
        phases[label] = {
            "substeps": int(m.sum()),
            "sim_time_s": float(t[m][-1] - t[m][0]),
            "hand_path_m": float(np.linalg.norm(np.diff(hand, axis=0), axis=1).sum()),
            "hand_speed_mean": float(sp.mean()) if len(sp) else None,
            "hand_speed_max": float(sp.max()) if len(sp) else None,
            "bowl_slip_m": float(np.linalg.norm(rel - rel[0], axis=1).max()) if rel is not None else None,
        }
    res["phases"] = phases

    # contacts between tracked objects
    pairs: dict[str, dict[str, Any]] = {}
    for sb, ga, gb, fn, n in d["contacts"]:
        key = "|".join(sorted((ga, gb)))
        p = pairs.setdefault(key, {"first_sub": sb, "first_t": None, "peak_fn": 0.0, "impulse": 0.0, "substeps": 0})
        p["peak_fn"] = max(p["peak_fn"], fn)
        p["impulse"] += fn * DT
        p["substeps"] += 1
        if p["first_t"] is None:
            idx = np.searchsorted(sub, sb)
            p["first_t"] = float(t[min(idx, len(t) - 1)])
    res["contacts"] = pairs

    # bowl vertical speed just before the first bowl-plate contact
    key = "|".join(sorted((bowl, plate)))
    if key in pairs and bowl in d["pos"]:
        i0 = int(np.searchsorted(sub, pairs[key]["first_sub"]))
        lo = max(0, i0 - 10)
        z = d["pos"][bowl][lo : i0 + 1, 2]
        res["bowl_vz_before_plate_contact"] = float((z[-1] - z[0]) / (max(1, len(z) - 1) * DT)) if len(z) > 1 else None

    # neighbours: max displacement / rotation from the start
    nb = {}
    for name, arr in d["pos"].items():
        if name == bowl:
            continue
        q = d["quat"][name]
        nb[name] = {
            "max_disp_m": float(np.linalg.norm(arr - arr[0], axis=1).max()),
            "max_rot_rad": float(max(_quat_angle(q[0], qi) for qi in q[:: max(1, len(q) // 200)])),
            "final_disp_m": float(np.linalg.norm(arr[-1] - arr[0])),
        }
    res["neighbours"] = nb

    # final placement
    b1 = np.array(out["truth1"][bowl]["pos"])
    p1 = np.array(out["truth1"][plate]["pos"])
    res["bowl_to_plate_xy_m"] = float(np.linalg.norm(b1[:2] - p1[:2]))
    res["bowl_final"] = b1.tolist()
    res["plate_final"] = p1.tolist()
    return res
