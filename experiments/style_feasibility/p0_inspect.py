"""Phase 0 / step 1: boot env-only, print the task card and the sim's body names."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Session, dump_json  # noqa: E402

suite, task, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
out = Path(sys.argv[4])

with Session(suite, task, seed, out, env_only=True) as s:
    print("startup_s", round(s.startup_s, 1))
    print("task:", s.card.task_language)
    print("objects:", s.card.object_names)
    info = s.probe.info()
    print({k: v for k, v in info.items() if k not in ("bodies",)})
    objs = [b for b in info["bodies"] if not b.startswith(("robot0", "gripper0", "mount0"))]
    print("non-robot bodies:", objs)
    p = s.probe.poses(s.card.object_names)
    for k, v in p["poses"].items():
        print(k, v["body"], [round(x, 3) for x in v["pos"]])
    dump_json(out / "probe_info.json", {"info": info, "poses": p})
