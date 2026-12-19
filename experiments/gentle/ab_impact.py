"""Summarise grip force and placement impact of play runs (gentle vs. baseline).

usage: python experiments/gentle/ab_impact.py runs/ab/*_t*
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path


def analyse(run: Path) -> dict:
    result = json.loads((run / "result.json").read_text()) if (run / "result.json").exists() else {}
    recs = [json.loads(line) for line in (run / "calls.jsonl").open()] if (run / "calls.jsonl").exists() else []
    grips = [(r.get("tool"), (r.get("summary") or {}).get("grip")) for r in recs if r.get("ok")]
    grips = [(t, g) for t, g in grips if isinstance(g, dict)]
    held = collections.Counter(g.get("held") for _, g in grips if g.get("held"))
    obj = held.most_common(1)[0][0] if held else None
    airborne = False
    impact = 0.0
    impact_tool = None
    grip_peak = 0.0
    hold = []
    tools = []
    for tool, g in grips:
        if obj is None or g.get("object") != obj:
            continue
        weight = g.get("weight_n") or 0.0
        if g.get("held") == obj:
            grip_peak = max(grip_peak, max(g.get("peak_n") or [0.0]))
            if float(g.get("support_n") or 0.0) < 0.5 * weight:
                airborne = True
                hold.append(max(g.get("force_n") or [0.0]))
        if airborne:
            tools.append(tool)
            peak = float(g.get("support_peak_n") or 0.0)
            if peak > impact:
                impact, impact_tool = peak, tool
    return {
        "run": run.name,
        "success": result.get("environment_success"),
        "object": obj,
        "impact_n": round(impact, 2) if airborne else None,
        "impact_tool": impact_tool,
        "grip_peak_n": round(grip_peak, 2),
        "grip_hold_n": round(statistics.median(hold), 2) if hold else None,
        "used_place": "place" in tools,
        "env_steps": result.get("env_steps"),
        "wall_s": round(result.get("total_wall_s") or 0.0),
    }


def main() -> None:
    rows = [analyse(Path(p)) for p in sys.argv[1:]]
    keys = list(rows[0]) if rows else []
    print("\t".join(keys))
    for r in rows:
        print("\t".join(str(r[k]) for k in keys))
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["run"].split("_t")[0]].append(r)
    for arm, rs in sorted(groups.items()):
        imp = [r["impact_n"] for r in rs if r["impact_n"] is not None]
        gp = [r["grip_peak_n"] for r in rs if r["grip_peak_n"]]
        print(
            f"{arm}: success {sum(bool(r['success']) for r in rs)}/{len(rs)}"
            f"  impact median {statistics.median(imp) if imp else None} max {max(imp) if imp else None}"
            f"  grip peak median {statistics.median(gp) if gp else None}"
        )


if __name__ == "__main__":
    main()
