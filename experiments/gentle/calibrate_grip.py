"""Stage 0 of the gentle style: how does a gripper command map to a real grip force?

Builds a LIBERO scene in-process, hooks ``sim.step`` so every physics substep
records, per finger, the summed normal contact force against the target object
plus the gripper actuator ctrl / force / finger position, then sweeps the
number of closing steps ``k`` (each +1 command moves the gripper's internal
target by 0.2; 0 holds it) and reports the force actually produced.

    source /workdata/rpent/env.sh
    python experiments/gentle/calibrate_grip.py --out runs/gentle_calib
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

os.environ.setdefault("LIBERO_TYPE", "pro")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from liberopro.liberopro import benchmark, get_libero_path  # noqa: E402
from liberopro.liberopro.envs import OffScreenRenderEnv  # noqa: E402

ACTION_SCALE = 0.05  # OSC_POSE: action 1.0 == 0.05 m
COLS = ["phase", "cstep", "F_left", "F_right", "ctrl_l", "ctrl_r", "act_l", "act_r", "q_l", "q_r", "obj_z"]


class Tele:
    """Per-physics-substep recorder (hooks ``sim.step``)."""

    def __init__(self, env, obj_name: str):
        self.env, self.obj_name = env, obj_name
        self.phase = "-"
        self.rows: list[list] = []
        self.control_step = 0
        self.bind()

    def bind(self) -> None:
        """(Re)attach to the current sim: ``env.reset()`` builds a new one."""
        env, obj_name = self.env, self.obj_name
        self.robo = env.env
        self.sim = self.robo.sim
        self.m = self.sim.model._model
        self.d = self.sim.data._data
        m = self.m
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)  # noqa: E731
        self.obj_body = bid(f"{obj_name}_main")
        self.obj_root = int(m.body_rootid[self.obj_body])
        self.finger_bodies = {
            0: {bid("gripper0_right_leftfinger"), bid("gripper0_right_finger_joint1_tip")},
            1: {bid("gripper0_right_rightfinger"), bid("gripper0_right_finger_joint2_tip")},
        }
        self.act_idx = (m.nu - 2, m.nu - 1)
        self.qadr = [int(m.jnt_qposadr[m.actuator_trnid[a, 0]]) for a in self.act_idx]
        # robosuite runs mj_step1 + (controller) + mj_step2 per substep when
        # use_sim_step_split is on, plain mj_step otherwise; sample after either.
        for name in ("step", "step2"):
            orig = getattr(self.sim, name)

            def hooked(*a, _orig=orig, **k):
                out = _orig(*a, **k)
                self.sample()
                return out

            setattr(self.sim, name, hooked)

    def _is_obj(self, body: int) -> bool:
        return int(self.m.body_rootid[body]) == self.obj_root

    def sample(self) -> None:
        m, d = self.m, self.d
        force = [0.0, 0.0]
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
            for f, fb in self.finger_bodies.items():
                if (b1 in fb and self._is_obj(b2)) or (b2 in fb and self._is_obj(b1)):
                    f6 = np.zeros(6)
                    mujoco.mj_contactForce(m, d, i, f6)
                    force[f] += abs(float(f6[0]))
        a0, a1 = self.act_idx
        self.rows.append([self.phase, self.control_step, force[0], force[1],
                          float(d.ctrl[a0]), float(d.ctrl[a1]),
                          float(d.actuator_force[a0]), float(d.actuator_force[a1]),
                          float(d.qpos[self.qadr[0]]), float(d.qpos[self.qadr[1]]),
                          float(d.xpos[self.obj_body][2])])

    def obj_pos(self) -> np.ndarray:
        return self.d.xpos[self.obj_body].copy()


class Rig:
    def __init__(self, suite: str, task: int, obj: str, seed: int):
        self.b = benchmark.get_benchmark(suite)()
        t = self.b.get_task(task)
        path = os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file)
        self.env = OffScreenRenderEnv(bddl_file_name=path, camera_heights=64, camera_widths=64,
                                      camera_depths=False)
        self.env.seed(seed)
        self.env.reset()
        states = self.b.get_task_init_states(task)
        self.init = states[seed % len(states)]
        self.tele = Tele(self.env, obj)
        self.obs = None

    def reset(self) -> None:
        self.env.reset()
        self.tele.bind()
        self.obs = self.env.set_init_state(self.init)
        for _ in range(10):
            self.step(np.zeros(7), "settle")
        self.tele.rows.clear()

    def step(self, action, phase: str):
        self.tele.phase = phase
        self.obs, *_ = self.env.step(action)
        self.tele.control_step += 1

    @property
    def eef(self) -> np.ndarray:
        return np.asarray(self.obs["robot0_eef_pos"])

    def goto(self, target, grip: float, phase: str, tol=0.006, clip=0.02, max_steps=120) -> float:
        for _ in range(max_steps):
            delta = np.asarray(target) - self.eef
            dist = float(np.linalg.norm(delta))
            if dist < tol:
                break
            delta = delta * min(1.0, clip / max(dist, 1e-9))
            a = np.zeros(7)
            a[:3] = delta / ACTION_SCALE
            a[6] = grip
            self.step(a, phase)
        return float(np.linalg.norm(np.asarray(target) - self.eef))


def trial(rig: Rig, k: int, grasp_dz: float, lift: float, hold_steps: int) -> dict:
    rig.reset()
    o = rig.tele.obj_pos()
    rig.goto(o + [0, 0, 0.15], -1.0, "approach")
    rig.goto(o + [0, 0, grasp_dz], -1.0, "descend", tol=0.004, clip=0.01)
    rig.tele.rows.clear()
    z0_obj, z0_eef = rig.tele.obj_pos()[2], rig.eef[2]
    for _ in range(k):
        rig.step(np.r_[np.zeros(6), 1.0], "close")
    for _ in range(hold_steps):
        rig.step(np.zeros(7), "hold")  # action 0 == keep the current target
    rig.goto(rig.eef + [0, 0, lift], 0.0, "lift", tol=0.004, clip=0.01)
    for _ in range(10):
        rig.step(np.zeros(7), "carry")
    rows = rig.tele.rows
    by = lambda ph: [r for r in rows if r[0] == ph]  # noqa: E731
    F = lambda rs: np.array([[r[2], r[3]] for r in rs]) if rs else np.zeros((1, 2))  # noqa: E731
    hold, close, lift_rows, carry = by("hold"), by("close"), by("lift"), by("carry")
    last = hold[-75:]
    dz_obj, dz_eef = rig.tele.obj_pos()[2] - z0_obj, rig.eef[2] - z0_eef
    return {
        "k": k,
        "ctrl_target_m": float(np.mean([r[4] for r in last])) if last else None,
        "hold_force_L": float(F(last)[:, 0].mean()), "hold_force_R": float(F(last)[:, 1].mean()),
        "close_peak_L": float(F(close)[:, 0].max()), "close_peak_R": float(F(close)[:, 1].max()),
        "lift_peak_L": float(F(lift_rows)[:, 0].max()), "lift_peak_R": float(F(lift_rows)[:, 1].max()),
        "carry_force_L": float(F(carry)[:, 0].mean()), "carry_force_R": float(F(carry)[:, 1].mean()),
        "act_force_L": float(np.mean([r[6] for r in last])) if last else None,
        "finger_q": float(np.mean([r[8] for r in last])) if last else None,
        "obj_dz": float(dz_obj), "eef_dz": float(dz_eef), "slip_m": float(dz_eef - dz_obj),
        "held": bool(dz_obj > 0.5 * lift), "n_substeps": len(rows), "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="libero_object")
    ap.add_argument("--task", type=int, default=2)
    ap.add_argument("--obj", default="alphabet_soup_1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grasp-dz", type=float, default=0.02, help="eef z relative to the object body origin")
    ap.add_argument("--ks", default="1,2,3,4,5,6,8,10")
    ap.add_argument("--lift", type=float, default=0.10)
    ap.add_argument("--hold-steps", type=int, default=15)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--out", default="runs/gentle_calib")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rig = Rig(args.suite, args.task, args.obj, args.seed)
    m = rig.tele.m
    print("object geoms:", [(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g), m.geom_size[g].round(3).tolist())
                           for g in range(m.ngeom) if int(m.body_rootid[m.geom_bodyid[g]]) == rig.tele.obj_root][:6])
    summary = []
    for k in [int(x) for x in args.ks.split(",")]:
        for rep in range(args.reps):
            r = trial(rig, k, args.grasp_dz, args.lift, args.hold_steps)
            with open(out / f"trial_k{k}_r{rep}.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(COLS)
                w.writerows(r.pop("rows"))
            r["rep"] = rep
            summary.append(r)
            print(f"k={k:2d} rep={rep} target={r['ctrl_target_m']:.4f}m hold F(L,R)=({r['hold_force_L']:.2f},{r['hold_force_R']:.2f})N "
                  f"close-peak=({r['close_peak_L']:.2f},{r['close_peak_R']:.2f}) lift-peak=({r['lift_peak_L']:.2f},{r['lift_peak_R']:.2f}) "
                  f"act={r['act_force_L']:.2f} q={r['finger_q']:.4f} slip={r['slip_m']*1000:.1f}mm held={r['held']}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
