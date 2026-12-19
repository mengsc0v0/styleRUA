"""Phase 0 / step 2: one scripted bowl-to-plate episode with the probe recording."""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from harness import Session, dump_json  # noqa: E402
import scenario  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--suite", default="libero_spatial_swap")
ap.add_argument("--task", type=int, default=0)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
ap.add_argument("--cuda-device", type=int, default=0)
ap.add_argument("--cfg", default="{}", help="JSON overrides of scenario.DEFAULT_CFG")
a = ap.parse_args()

out = Path(a.out)
t0 = time.perf_counter()
with Session(a.suite, a.task, a.seed, out, cuda_device=a.cuda_device) as s:
    print("startup_s", round(s.startup_s, 1), "task:", s.card.task_language)
    res = scenario.run(s, json.loads(a.cfg))
    summ = scenario.summarize(res)
    summ["wall_s"] = time.perf_counter() - t0
    summ["task"] = s.card.task_language
    summ["seed"] = a.seed
    np.savez_compressed(
        out / "probe_data.npz",
        t=res["data"]["t"], sub=res["data"]["sub"], hand=res["data"]["hand"],
        **{f"pos__{k}": v for k, v in res["data"]["pos"].items()},
        **{f"quat__{k}": v for k, v in res["data"]["quat"].items()},
        contacts=np.array(res["data"]["contacts"], dtype=object),
        markers=np.array(res["data"]["markers"], dtype=object),
    )
    dump_json(out / "probe_summary.json", {"summary": summ, "log": res["log"],
                                           "truth0": res["truth0"], "truth1": res["truth1"]})
print(json.dumps(summ, indent=1))
