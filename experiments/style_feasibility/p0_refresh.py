"""Phase 0 / step 3: after the experimenter moves the plate, when does the agent see it?"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from harness import Session, dump_json  # noqa: E402

out = Path(sys.argv[1])
res = {}
with Session("libero_spatial_swap", 0, 0, out, env_only=True, cuda_device=int(sys.argv[2])) as s:
    robo, probe = s.robo, s.probe
    plate = "plate_1"
    p0 = np.array(probe.poses([plate])["poses"][plate]["pos"])
    step0 = robo.state().step if hasattr(robo.state(), "step") else None
    img0 = robo.image("agentview").astype(int)
    w0 = np.asarray(robo.world_map("agentview"), dtype=float)
    res["plate_before"] = p0.tolist()
    res["state_step_before"] = step0

    r = probe.set_pose(plate, [p0[0], p0[1] + 0.06, p0[2] + 0.002])
    res["set_pose"] = r
    probe.start([plate])  # record settling

    def seen(label):
        st = robo.state()
        img = robo.image("agentview").astype(int)
        diff = int((np.abs(img - img0).sum(axis=2) > 30).sum())
        truth = np.array(probe.poses([plate])["poses"][plate]["pos"])
        res[label] = {
            "state_step": getattr(st, "step", None),
            "changed_pixels_vs_before": diff,
            "truth_plate_xy": truth[:2].round(4).tolist(),
        }
        print(label, res[label])

    seen("after_set_pose_no_motion")          # (a) nothing stateful has happened
    robo.back_project(500, 500)               # (b) a read-only call
    seen("after_read_only_call")
    g = robo.set_gripper(-1, steps=1)         # (c) cheapest stateful call (1 sim step)
    res["set_gripper_1step"] = repr(g)
    seen("after_1step_set_gripper")
    # (d) does the new frame show the plate at its new location?
    w1 = np.asarray(robo.world_map("agentview"), dtype=float)
    dz = np.abs(w1 - w0).sum(axis=2)
    ys, xs = np.where(dz > 0.02)
    if len(ys):
        res["changed_world_pixels"] = int(len(ys))
        res["changed_world_centroid_xy"] = w1[ys, xs][:, :2].mean(axis=0).round(3).tolist()
    probe.stop()
    d = probe.read()
    pz = d["pos"][plate]
    res["plate_settle_drift_m"] = float(np.linalg.norm(pz[-1] - pz[0]))
    res["plate_final"] = pz[-1].tolist()
dump_json(out / "refresh.json", res)
print(res)
