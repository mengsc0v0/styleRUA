"""Baseline-vs-cautious table on the LIBERO-MAX cases (runs/cautious/<agent>_<case>_<arm>).

usage: python experiments/cautious/ab_cautious.py [runs/cautious ...]

Per episode, from result.json, calls.jsonl and the scene monitor in states.json
(privileged, evaluation only; collected identically for both agents):
- ``succ``: environment success;  ``fired``: the dynamic event happened;
- ``coll``: unexpected contacts (> 0.5 N) of the robot / held object with a
  non-task object (necessary contact - target, receptacle, table - excluded);
- ``dist``: non-task objects displaced > 10 mm or tilted > 15 deg by the robot
  (event-moved objects are re-baselined after the event); ``tip``: tilted > 45 deg;
- ``clear``: closest approach (mm) of gripper / held object to a non-task object;
- ``LDS``: success without any collision or disturbance;
- ``looks`` / ``relook`` / ``wrist``: perception calls (segment, image fetch, ...)
  / of them on a fresh observation (not the step-0 images) / on the wrist camera;
- ``guard``: guard stops; ``via``: move_to calls with a detour/via path;
- ``wall`` (s), ``llm`` (requests), ``tok_k``.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

LOOKS = ("segment", "show", "image", "world_map", "back_project", "region_center", "artifact")


def _look(c: dict) -> tuple[bool, bool, bool]:
    """(perception call, on a fresh observation - not the step-0 images, on the wrist camera)."""
    kw = c.get("kwargs") or {}
    if c.get("tool") not in LOOKS:
        return False, False, False
    return True, kw.get("step", -1) != 0, kw.get("camera") == "wrist" or str(kw.get("name", "")).startswith("wrist")
REPLAN = ("target_relocation", "receptacle_relocation", "obstacle_insertion")


def episode(run: Path) -> dict | None:
    if not (run / "result.json").exists():
        return None
    r = json.loads((run / "result.json").read_text())
    g = r.get("generation") or {}
    calls = [json.loads(x) for x in (run / "calls.jsonl").read_text().splitlines() if x.strip()] \
        if (run / "calls.jsonl").exists() else []
    scene = {}
    if (run / "states.json").exists():
        for s in json.loads((run / "states.json").read_text()).get("steps") or []:
            sc = ((s.get("extras") or {}).get("ground_truth") or {}).get("scene")
            if isinstance(sc, dict):
                scene = sc
    agent, rest = run.name.split("_", 1)
    case, arm = rest.rsplit("_", 1)
    objs = scene.get("objects") or {}
    dist = [n for n, o in objs.items() if o.get("max_disp_mm", 0) > 10 or o.get("max_tilt_deg", 0) > 15]
    tip = [n for n, o in objs.items() if o.get("max_tilt_deg", 0) > 45]
    contacts = scene.get("contacts") or []
    ok = bool(r.get("environment_success"))
    return {
        "agent": agent, "case": case, "arm": arm, "succ": ok, "status": r.get("status"),
        "fired": scene.get("event_step") is not None, "monitor": bool(scene),
        "coll": len(contacts), "dist": len(dist), "tip": len(tip),
        "hit": sorted({c["other"] for c in contacts} | set(dist)),
        "clear": scene.get("min_clearance_mm"),
        "LDS": ok and not contacts and not dist,
        "looks": sum(_look(c)[0] for c in calls),
        "relook": sum(_look(c)[1] for c in calls),
        "wrist": sum(_look(c)[2] for c in calls),
        "guard": sum(bool(((c.get("summary") or {}).get("guard") or {}).get("stopped")) for c in calls),
        "via": sum(c.get("tool") == "move_to" and bool((c.get("kwargs") or {}).get("via")) for c in calls),
        "wall": r.get("policy_wall_s") or 0.0, "llm": g.get("requests") or 0,
        "tok_k": (g.get("total_tokens") or 0) / 1000,
    }


def main() -> None:
    eps = []
    for d in sys.argv[1:] or ["runs/cautious"]:
        for run in sorted(Path(d).iterdir()):
            if run.is_dir() and (e := episode(run)):
                eps.append(e)
    cols = ("succ", "fired", "coll", "dist", "tip", "clear", "LDS", "looks", "relook", "wrist", "guard", "via", "wall", "llm", "tok_k")
    fmt = "{:<9}{:<23}{:<8}" + "{:>7}" * len(cols) + "  {}"
    print(fmt.format("agent", "case", "arm", *cols, "hit"))
    for e in sorted(eps, key=lambda e: (e["case"], e["arm"], e["agent"])):
        cells = ["-" if e[c] is None else ("y" if e[c] else "n") if isinstance(e[c], bool) else
                 f"{e[c]:.0f}" for c in cols]
        print(fmt.format(e["agent"], e["case"], e["arm"], *cells, ",".join(e["hit"])))
    print()
    for agent in sorted({e["agent"] for e in eps}):
        a = [e for e in eps if e["agent"] == agent]
        dyn = [e for e in a if e["arm"] == "dynamic" and e["fired"]]
        rep = [e for e in dyn if e["case"] in REPLAN]
        cont = {e["case"]: e for e in dyn if e["case"] not in REPLAN}
        base = {e["case"]: e for e in a if e["arm"] == "base"}
        n = len(a)
        mean = lambda k, xs=a: statistics.mean(x[k] for x in xs) if xs else 0  # noqa: E731
        clears = [e["clear"] for e in a if e["clear"] is not None]
        # unnecessary intervention: extra turns / looks a "continue" event caused vs the same case's base run
        extra = [(cont[c]["llm"] - base[c]["llm"], cont[c]["relook"] - base[c]["relook"]) for c in cont if c in base]
        print(f"{agent}: {n} episodes")
        print(f"  Task Success            {sum(e['succ'] for e in a)}/{n}")
        print(f"  Collision Rate          {sum(e['coll'] > 0 for e in a)}/{n}  (contacts total {sum(e['coll'] for e in a)})")
        print(f"  Disturbance Rate        {sum(e['dist'] > 0 for e in a)}/{n}  (tip-overs {sum(e['tip'] for e in a)})")
        print(f"  Low-Disturbance Success {sum(e['LDS'] for e in a)}/{n}")
        print(f"  Perturbed Success       {sum(e['succ'] for e in dyn)}/{len(dyn)}  (dynamic, event fired)")
        print(f"  Recovery Success        {sum(e['succ'] for e in rep)}/{len(rep)}  (replan-type events)")
        print(f"  Min Clearance mm        median {statistics.median(clears) if clears else '-'}  min {min(clears) if clears else '-'}"
              f"  (episodes touching, clearance 0: {sum(c == 0 for c in clears)}/{len(clears)})")
        if extra:
            print(f"  Unnecessary Interv.     continue-events: +{statistics.mean(x for x, _ in extra):.1f} turns, "
                  f"+{statistics.mean(y for _, y in extra):.1f} fresh looks vs base (n={len(extra)})")
        print(f"  looks {mean('looks'):.1f} (fresh {mean('relook'):.1f}, wrist {mean('wrist'):.1f})  guard stops {sum(e['guard'] for e in a)}  "
              f"via moves {mean('via'):.1f}  wall {mean('wall'):.0f}s  llm {mean('llm'):.1f}  tok {mean('tok_k'):.0f}k")


if __name__ == "__main__":
    main()
