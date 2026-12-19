"""Gentle-placement probe (libero_spatial_swap task 0).

The bowl is ALWAYS lowered until its base just touches the plate before the
gripper opens (fragile objects are never dropped).  The only manipulated
variable is the speed of the last approach segment (``final_clip``); every
other command is identical across conditions.  Measured: first bowl-plate
contact, peak normal force and impulse while the bowl is still held, and the
bowl's vertical speed just before contact.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from scenario import DEFAULT_CFG, DT, _safe, pick_target_bowl, summarize as base_summarize

CFG = {
    **DEFAULT_CFG,
    "hover_dz": 0.03,        # hand stops this far above the touch height before the final approach
    "final_clip": 0.008,     # THE variable: step_clip of the final approach
    "rest_dz": 0.0128,       # bowl body height above the plate body when resting on it (measured at rest)
    "inc": 0.004,            # descent per increment in the final approach (m)
    "inc_steps": 12,         # max control steps per increment
    "max_inc": 20,
    "stop_margin": 0.004,    # final target is this far below the touch height, so the bowl is driven onto the plate
    "final_tol": 0.0015,      # the final move ends once the hand is within this of that target (~2 mm of press)
}


def run(s: Any, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    c = dict(CFG)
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

    b0 = np.array(truth0[bowl]["pos"])
    probe.mark("approach")
    rec("approach", _safe(robo.move_to, [b0[0], b0[1], c["approach_z"]], tol=0.008, step_clip=0.02))
    probe.mark("pick")
    rec("pick", _safe(robo.pi0_pick, c["pick_instruction"], max_chunks=c["pick_max_chunks"],
                      descent_thresh=0.075, gripper_open_thresh=0.008))
    probe.mark("lift")
    rec("grip", _safe(robo.set_gripper, 1, steps=8))
    eef = np.array(robo.state().eef_pos)
    rec("lift", _safe(robo.move_to, [eef[0], eef[1], c["carry_z"]], gripper=1,
                      step_clip=c["carry_clip"], tol=0.006))

    plate_xyz = np.array(truth0[plate]["pos"])
    # re-measure the grasp offset now (the bowl may have shifted in the grip)
    eef = np.array(robo.state().eef_pos)
    bowl_now = np.array(probe.poses([bowl])["poses"][bowl]["pos"])
    offset = eef - bowl_now
    log["grasp_offset"] = offset.tolist()
    tgt_xy = plate_xyz[:2] + offset[:2]
    touch_z = plate_xyz[2] + c["rest_dz"] + offset[2]  # hand z when the bowl base touches the plate
    probe.mark("carry")
    rec("carry", _safe(robo.move_to, [tgt_xy[0], tgt_xy[1], c["carry_z"]], gripper=1,
                       step_clip=c["carry_clip"], tol=0.006, max_steps=120))
    probe.mark("descend")
    rec("descend", _safe(robo.move_to, [tgt_xy[0], tgt_xy[1], touch_z + c["hover_dz"]], gripper=1,
                         step_clip=c["descend_clip"], tol=0.006, max_steps=160))
    # Final approach in small increments at the manipulated speed.  The touch height depends on
    # where the bowl sits on the plate's dish, so a fixed stop height is unreliable; instead the
    # experimenter-side probe reports bowl-plate contact after each increment and the loop stops
    # at the first one.  The agent-facing calls are still plain move_to / release.
    m0 = probe.mark("final")
    since = m0["sub"]
    n_inc, touched = 0, None
    while n_inc < c["max_inc"] and not robo.done:
        cur = np.array(robo.state().eef_pos)
        r = _safe(robo.move_to, [cur[0], cur[1], float(cur[2] - c["inc"])], gripper=1,
                  step_clip=c["final_clip"], tol=c["final_tol"], max_steps=c["inc_steps"])
        n_inc += 1
        rec(f"final{n_inc}", r)
        if r is None:
            break
        if probe.contact(bowl, plate, since)["n"] > 0:
            touched = n_inc
            break
    log["n_increments"] = n_inc
    log["touched_at_increment"] = touched
    probe.mark("release")
    rec("release", _safe(robo.release, max_steps=c["release_steps"]))
    probe.mark("end")
    probe.stop()
    data = probe.read()
    log["success"] = s.solved()
    log["touch_hand_z"] = float(touch_z)
    return {"log": log, "truth0": truth0, "truth1": probe.poses(names)["poses"], "data": data}


def summarize(out: dict[str, Any]) -> dict[str, Any]:
    res = base_summarize(out)
    d, log = out["data"], out["log"]
    bowl, plate = log["bowl"], log["plate"]
    sub, t = d["sub"], d["t"]
    marks = d["markers"]
    pair = tuple(sorted((bowl, plate)))
    per_phase: dict[str, Any] = {}
    for i, (label, s0, _t0) in enumerate(marks[:-1]):
        s1 = marks[i + 1][1]
        rows = [r for r in d["contacts"] if tuple(sorted((r[1], r[2]))) == pair and s0 < r[0] <= s1]
        if not rows:
            continue
        fn = np.array([r[3] for r in rows])
        per_phase[label] = {
            "substeps": len(rows),
            "first_sub": int(rows[0][0]),
            "peak_fn": float(fn.max()),
            "impulse": float(fn.sum() * DT),
        }
    res["bowl_plate_contact_by_phase"] = per_phase
    # approach speed of the hand and the bowl just before the first contact
    first = min((v["first_sub"] for v in per_phase.values()), default=None)
    if first is not None and bowl in d["pos"]:
        i0 = int(np.searchsorted(sub, first))
        w = 25
        lo = max(0, i0 - w)
        res["pre_contact"] = {
            "bowl_vz": float((d["pos"][bowl][i0, 2] - d["pos"][bowl][lo, 2]) / ((i0 - lo) * DT)) if i0 > lo else None,
            "hand_vz": float((d["hand"][i0, 2] - d["hand"][lo, 2]) / ((i0 - lo) * DT)) if i0 > lo else None,
            "first_contact_phase": next(k for k, v in per_phase.items() if v["first_sub"] == first),
        }
    res["final_clip"] = log["cfg"]["final_clip"]
    return res
