"""Run one measured scenario: --scenario {gentle,speed}."""

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from harness import Session, dump_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--scenario", required=True)
ap.add_argument("--suite", required=True)
ap.add_argument("--task", type=int, required=True)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--cuda-device", type=int, default=0)
ap.add_argument("--cfg", default="{}")
a = ap.parse_args()

mod = importlib.import_module(f"scenario_{a.scenario}")
out = Path(a.out)
t0 = time.perf_counter()
with Session(a.suite, a.task, a.seed, out, cuda_device=a.cuda_device) as s:
    res = mod.run(s, json.loads(a.cfg))
    summ = mod.summarize(res)
    summ["wall_total_s"] = time.perf_counter() - t0
    summ["task"] = s.card.task_language
    summ["seed"] = a.seed
    d = res["data"]
    np.savez_compressed(out / "probe_data.npz", t=d["t"], sub=d["sub"], hand=d["hand"],
                        **{f"pos__{k}": v for k, v in d["pos"].items()},
                        contacts=np.array(d["contacts"], dtype=object),
                        markers=np.array(d["markers"], dtype=object))
    dump_json(out / "probe_summary.json", {"summary": summ, "log": res["log"]})
print("DONE", json.dumps({k: summ[k] for k in ("success",) if k in summ}))
