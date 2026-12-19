"""Paired baseline-vs-swift table: success and where the time goes.

usage: python experiments/swift/ab_speed.py runs/ab_object runs/ab_swift ...
A run directory is ``<dir>/<arm>_t<task>``; a later directory overrides an
earlier one for the same (suite, arm, task).

Per episode:
- ``wall``: agent wall time from the first request to the end (``policy_wall_s``);
- ``sim``: simulated motion time, env steps x 0.05 s (20 Hz control);
- ``move``: wall time spent inside motion primitives;
- ``pause`` / ``n_pause``: robot standing still between two motion calls
  (model round trips, perception) - total seconds and count of gaps > 1 s;
- ``mm/st``: mean commanded travel per step of the held carries;
- ``llm``: model requests; ``recov``: re-picks + watch slowdowns/losses.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

DT = 0.05
PICKS = ("pi0_pick", "grasp")


def episode(run: Path) -> dict:
    r = json.loads((run / "result.json").read_text())
    g = r.get("generation") or {}
    calls = [json.loads(x) for x in (run / "calls.jsonl").read_text().splitlines() if x.strip()]
    moves = [c for c in calls if c.get("stateful") and c.get("ok")]
    gaps, end = [], None
    for c in moves:
        if end is not None:
            gaps.append(max(0.0, c["started_at"] - end))
        end = c["started_at"] + (c.get("elapsed_s") or 0.0)
    carries = [c for c in moves if c["tool"] == "move_to" and float(c["kwargs"].get("gripper", -1)) > 0]
    watch = [(c.get("summary") or {}).get("watch") or {} for c in carries]
    picks = sum(c["tool"] in PICKS for c in moves)
    return {
        "suite": r["suite"], "task": r["task"], "arm": run.name.split("_t")[0],
        "success": bool(r.get("environment_success")), "status": r.get("status"),
        "wall": r.get("policy_wall_s") or 0.0,
        "sim": (r.get("env_steps") or 0) * DT,
        "move": sum(c.get("elapsed_s") or 0.0 for c in moves),
        "pause": sum(gaps), "n_pause": sum(x > 1.0 for x in gaps),
        "clip": statistics.mean(float(c["kwargs"].get("step_clip", 0.025)) * 1e3 for c in carries) if carries else None,
        "llm": g.get("requests") or 0, "tok_k": (g.get("total_tokens") or 0) / 1000,
        "recov": max(0, picks - 1) + sum(w.get("slowdowns", 0) + bool(w.get("lost")) for w in watch),
    }


def main() -> None:
    eps: dict[tuple, dict] = {}
    for d in sys.argv[1:]:
        for run in sorted(Path(d).glob("*_t[0-9]*")):
            if run.is_dir() and (run / "result.json").exists() and (run / "calls.jsonl").exists():
                e = episode(run)
                eps[(e["suite"], e["arm"], e["task"])] = e
    cols = ("wall", "sim", "move", "pause", "n_pause", "clip", "llm", "tok_k", "recov")
    fmt = "{:<15}{:>3}  {:<9}{:<5}" + "{:>8}" * len(cols)
    print(fmt.format("suite", "t", "arm", "succ", "wall_s", "sim_s", "move_s", "pause_s", "n_pause",
                     "mm/st", "llm", "tok_k", "recov"))
    for k in sorted(eps):
        e = eps[k]
        print(fmt.format(e["suite"], e["task"], e["arm"], "yes" if e["success"] else "no",
                         *("-" if e[c] is None else f"{e[c]:.0f}" for c in cols)))
    arms = sorted({a for _, a, _ in eps} - {"baseline"})
    for arm in arms:
        pairs = [(eps[(s, "baseline", t)], eps[(s, arm, t)]) for (s, a, t) in eps
                 if a == "baseline" and (s, arm, t) in eps]
        if not pairs:
            continue
        both = [(b, x) for b, x in pairs if b["success"] and x["success"]]
        print(f"\n{arm}: {len(pairs)} pairs; success baseline {sum(b['success'] for b, _ in pairs)}"
              f"/{len(pairs)}, {arm} {sum(x['success'] for _, x in pairs)}/{len(pairs)}; both: {len(both)}")
        for c in cols:
            bs = [b[c] for b, _ in both if b[c] is not None]
            xs = [x[c] for _, x in both if x[c] is not None]
            if bs and xs:
                print(f"  {c:<8} mean baseline {statistics.mean(bs):7.1f}  {arm} {statistics.mean(xs):7.1f}"
                      f"   median {statistics.median(bs):7.1f} / {statistics.median(xs):7.1f}")


if __name__ == "__main__":
    main()
