"""Paired baseline-vs-precise table: success, placement error, tilt, cost.

usage: python experiments/precise/ab_table.py runs/ab_spatial runs/ab_goal ...
A run directory is ``<dir>/<arm>_t<task>``; a later directory overrides an
earlier one for the same (suite, arm, task), so reruns can be appended.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from ab_place import analyse  # noqa: E402

API = ("ReadTimeout", "ConnectTimeout", "SSL", "insufficient", "balance", "quota", "APIConnection")


def episode(run: Path) -> dict:
    r = json.loads((run / "result.json").read_text())
    g = r.get("generation") or {}
    rows = [x for x in (analyse(run) or []) if "error_norm_mm" in x]
    errs = [x["error_norm_mm"] for x in rows]
    tilts = [x.get("tilt_deg") or 0.0 for x in rows]
    ev = (run / "openai_events.jsonl").read_text() if (run / "openai_events.jsonl").exists() else ""
    api = not r.get("environment_success") and any(k in ev or k in str(r.get("error")) for k in API)
    return {
        "suite": r["suite"], "task": r["task"], "arm": run.name.split("_t")[0],
        "success": bool(r.get("environment_success")), "status": r.get("status"), "api_fail": api,
        "err": max(errs) if errs else None, "tilt": max(tilts) if tilts else None,
        "steps": r.get("env_steps"), "turns": r.get("tool_turns"),
        "wall_s": r.get("policy_wall_s") or 0.0, "tok_k": (g.get("total_tokens") or 0) / 1000,
    }


def main() -> None:
    eps: dict[tuple, dict] = {}
    for d in sys.argv[1:]:
        for run in sorted(Path(d).glob("*_t[0-9]*")):
            if run.is_dir() and (run / "result.json").exists():
                e = episode(run)
                eps[(e["suite"], e["arm"], e["task"])] = e
    fmt = "{:<15}{:>3}  {:<9}{:<5}{:>8}{:>7}{:>7}{:>6}{:>7}{:>8}  {}"
    print(fmt.format("suite", "t", "arm", "succ", "err_mm", "tilt", "steps", "turn", "min", "tok_k", "note"))
    for k in sorted(eps):
        e = eps[k]
        print(fmt.format(e["suite"], e["task"], e["arm"], "yes" if e["success"] else "no",
                         "-" if e["err"] is None else f"{e['err']:.1f}",
                         "-" if e["tilt"] is None else f"{e['tilt']:.1f}",
                         e["steps"], e["turns"], f"{e['wall_s'] / 60:.1f}", f"{e['tok_k']:.0f}",
                         "API" if e["api_fail"] else e["status"] if e["status"] != "completed" else ""))
    pairs = [(eps[(s, "baseline", t)], eps[(s, "precise", t)]) for (s, a, t) in eps
             if a == "baseline" and (s, "precise", t) in eps]
    pairs = [(b, p) for b, p in pairs if not b["api_fail"] and not p["api_fail"]]
    both = [(b, p) for b, p in pairs if b["success"] and p["success"] and b["err"] is not None and p["err"] is not None]
    med = lambda xs: statistics.median(xs) if xs else float("nan")  # noqa: E731
    print(f"\npairs without API failure: {len(pairs)}; "
          f"success baseline {sum(b['success'] for b, _ in pairs)}/{len(pairs)}, "
          f"precise {sum(p['success'] for _, p in pairs)}/{len(pairs)}")
    print(f"both succeeded: {len(both)}")
    for name, key, scale in (("err_mm", "err", 1), ("tilt", "tilt", 1), ("steps", "steps", 1),
                             ("turns", "turns", 1), ("min", "wall_s", 1 / 60), ("tok_k", "tok_k", 1)):
        bs = [b[key] * scale for b, _ in both]
        ps = [p[key] * scale for _, p in both]
        print(f"  {name:<7} median baseline {med(bs):8.1f}  precise {med(ps):8.1f}   mean {statistics.mean(bs):8.1f} / {statistics.mean(ps):8.1f}")
    for lim in (5, 10):
        print(f"  err < {lim} mm: baseline {sum(b['err'] < lim for b, _ in both)}/{len(both)}, "
              f"precise {sum(p['err'] < lim for _, p in both)}/{len(both)}")
    print(f"  precise better in {sum(p['err'] < b['err'] for b, p in both)}/{len(both)} pairs")


if __name__ == "__main__":
    main()
