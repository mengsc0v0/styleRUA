"""Placement accuracy of play runs from experimenter-side ground truth.

RPent writes ``extras.ground_truth`` (goal + object/region poses) into
states.json; older runs only have ``extras.poses`` (bodies), for which the goal
is read from the BDDL and an ``In`` region is measured at its owner's origin.
final xy error = aim (eef at last hold - target) + in-hand (object - eef while
held) + landing (object at the end - object at last hold), all in mm.

usage: python experiments/precise/ab_place.py runs/ab_spatial/*_t*
"""

from __future__ import annotations

import collections
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np

from pyrualean.style import placement_errors


def bddl_goal(suite: str, task: int) -> list[list[str]]:
    from liberopro.liberopro import benchmark

    bddl = Path(benchmark.get_benchmark_dict()[suite]().get_task_bddl_file_path(task)).read_text()
    goal = re.search(r"\(:goal\s*\(And(.*)\)\s*\)", bddl, re.I | re.S).group(1)
    out = []
    for rel, *args in (m.split() for m in re.findall(r"\(([^()]+)\)", goal)):
        # shortcut: old runs lack region poses; use the region's owner body
        out.append([rel, *[re.sub(r"_[a-z]+_region$", "", a) if rel.lower() == "in" else a for a in args]])
    return out


def snapshot(step: dict, goal: list | None) -> dict:
    ex = step["extras"]
    return ex["ground_truth"] if "ground_truth" in ex else {"goal": goal, "poses": ex["poses"]}


def analyse(run: Path) -> list[dict]:
    res = json.loads((run / "result.json").read_text())
    steps = [s for s in json.loads((run / "states.json").read_text())["steps"]
             if {"ground_truth", "poses"} & set(s.get("extras", {}))]
    base = {"run": run.name, "success": res.get("environment_success"), "env_steps": res.get("env_steps")}
    if not steps:
        return [base]
    goal = None if "ground_truth" in steps[-1]["extras"] else bddl_goal(res["suite"], int(res["task"]))
    first, last = snapshot(steps[0], goal), snapshot(steps[-1], goal)
    rows = []
    for e in placement_errors(last, first):
        row = {**base, **{k: e[k] for k in ("object", "target", "error_mm", "error_norm_mm", "tilt_deg")}}
        held = [s for s in steps if ((s.get("result") or {}).get("grip") or {}).get("held") == e["object"]]
        if held:
            h = held[-1]
            p = snapshot(h, goal)["poses"]
            eef = np.array(h["state"]["robot0_eef_pos"][:2])
            xy = lambda q, n: np.array(q[n][:2])  # noqa: E731
            end = last["poses"]
            for k, v in (("aim", eef - xy(end, e["target"])), ("in_hand", xy(p, e["object"]) - eef),
                         ("landing", xy(end, e["object"]) - xy(p, e["object"]))):
                row[k + "_mm"] = [round(float(a) * 1e3, 1) for a in v]
        rows.append(row)
    return rows or [base]


def main() -> None:
    rows = [r for p in sys.argv[1:] if Path(p, "result.json").exists() for r in analyse(Path(p))]
    for r in rows:
        print(r)
    groups = collections.defaultdict(list)
    for r in rows:
        groups[r["run"].split("_t")[0]].append(r)
    for arm, rs in sorted(groups.items()):
        fe = [r["error_norm_mm"] for r in rs if r.get("success") and "error_norm_mm" in r]
        tl = [r["tilt_deg"] for r in rs if r.get("success") and r.get("tilt_deg") is not None]
        st = [r["env_steps"] for r in {r["run"]: r for r in rs}.values() if r.get("env_steps")]
        print(f"{arm}: success {len({r['run'] for r in rs if r['success']})}/{len({r['run'] for r in rs})}"
              f"  error_mm median {statistics.median(fe) if fe else None} max {max(fe) if fe else None}"
              f"  tilt median {statistics.median(tl) if tl else None}"
              f"  steps median {statistics.median(st) if st else None}")


if __name__ == "__main__":
    main()
