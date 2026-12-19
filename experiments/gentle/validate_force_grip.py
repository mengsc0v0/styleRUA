"""Stage 0b: does the continuous force controller track arbitrary target forces?

    source /workdata/rpent/env.sh
    python experiments/gentle/validate_force_grip.py --out runs/gentle_force
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import calibrate_grip as cg  # noqa: E402
import force_grip as fg  # noqa: E402


def trial(rig: cg.Rig, target: float, approach_mm: float, build_mm: float, grasp_dz: float, lift: float, hold: int, close: int) -> dict:
    rig.reset()
    fg.install(rig.tele.robo)
    fg.Grip.log.clear()
    fg.Grip.clear()
    o = rig.tele.obj_pos()
    rig.goto(o + [0, 0, 0.15], -1.0, "approach")
    rig.goto(o + [0, 0, grasp_dz], -1.0, "descend", tol=0.004, clip=0.01)
    rig.tele.rows.clear()
    fg.Grip.log.clear()
    z0_obj, z0_eef = rig.tele.obj_pos()[2], rig.eef[2]
    fg.Grip.set_force(target, approach_mm, build_mm)
    fg.Grip.width = fg.W_OPEN
    for _ in range(close):
        rig.step(np.r_[np.zeros(6), 1.0], "close")
    for _ in range(hold):
        rig.step(np.r_[np.zeros(6), 1.0], "hold")  # +1: "keep holding" -- must not squeeze to full force
    n_close_hold = len(fg.Grip.log)
    rig.goto(rig.eef + [0, 0, lift], 1.0, "lift", tol=0.004, clip=0.01)
    for _ in range(10):
        rig.step(np.r_[np.zeros(6), 1.0], "carry")
    log = np.array(fg.Grip.log)  # target, F0, F1, width per control step
    closelog = log[:close]
    holdlog = log[close:n_close_hold]
    lift_log = log[n_close_hold:]
    f_mean = lambda a: a[:, 1:3].mean(axis=1)  # noqa: E731
    # first control step with measurable force, and 90% rise
    fm = f_mean(closelog)
    t_contact = int(np.argmax(fm > 0.05)) if (fm > 0.05).any() else -1
    t90 = int(np.argmax(fm > 0.9 * target)) if (fm > 0.9 * target).any() else -1
    sub_peak = max((max(r[2], r[3]) for r in rig.tele.rows if r[0] == "close"), default=0.0)
    dz_obj, dz_eef = rig.tele.obj_pos()[2] - z0_obj, rig.eef[2] - z0_eef
    return {
        "target": target,
        "steady_mean": float(f_mean(holdlog)[-8:].mean()),
        "steady_sd": float(f_mean(holdlog)[-8:].std()),
        "steady_L": float(holdlog[-8:, 1].mean()),
        "steady_R": float(holdlog[-8:, 2].mean()),
        "lift_mean": float(f_mean(lift_log).mean()),
        "lift_min": float(f_mean(lift_log).min()),
        "overshoot_ctl": float(fm.max() - target),
        "peak_substep": float(sub_peak),
        "peak_ratio": float(sub_peak / target),
        "t_contact": t_contact,
        "t90": t90,
        "slip_mm": float((dz_eef - dz_obj) * 1000),
        "held": bool(dz_obj > 0.5 * lift),
        "width_end": float(log[-1, 3]),
        "log": log,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", default="0.5,1,1.5,2,3,5,8,12,16")
    ap.add_argument("--approach-mm", type=float, default=0.5)
    ap.add_argument("--build-mm", type=float, default=0.5)
    ap.add_argument("--close", type=int, default=120)
    ap.add_argument("--mode", default="max")
    ap.add_argument("--obj", default="alphabet_soup_1")
    ap.add_argument("--grasp-dz", type=float, default=0.02)
    ap.add_argument("--lift", type=float, default=0.10)
    ap.add_argument("--hold", type=int, default=25)
    ap.add_argument("--out", default="runs/gentle_force")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fg.Grip.mode = a.mode
    rig = cg.Rig("libero_object", 2, a.obj, 0)
    # per-control-step sanity: substeps must be 25 so the force average is meaningful
    summary = []
    for t in [float(x) for x in a.targets.split(",")]:
        r = trial(rig, t, a.approach_mm, a.build_mm, a.grasp_dz, a.lift, a.hold, a.close)
        np.savetxt(out / f"log_F{t:g}.csv", r.pop("log"), delimiter=",", header="target,F_left,F_right,width", comments="")
        summary.append(r)
        print(
            f"target {t:5.1f} N -> steady {r['steady_mean']:6.2f} N (sd {r['steady_sd']:.2f}; L {r['steady_L']:.2f} R {r['steady_R']:.2f}) "
            f"lift {r['lift_mean']:6.2f} (min {r['lift_min']:.2f}) peak/ctl-step +{r['overshoot_ctl']:.2f} finger-peak {r['peak_substep']:.2f} ({r['peak_ratio']:.2f}x) "
            f"contact@{r['t_contact']} t90@{r['t90']} slip {r['slip_mm']:.1f}mm held={r['held']}"
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
