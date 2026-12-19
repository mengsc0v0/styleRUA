"""Experimenter-side measurement probe for LIBERO runs (not visible to the agent).

Two halves:

* worker side (runs inside RPent's simulator subprocess): hooks the robosuite
  env so every physics substep (500 Hz) records the eef/object poses and the
  contact forces between tracked objects.  Installed by patching
  ``OffScreenRenderEnv.__init__`` of the worker's own class, so it survives
  RPent's reconfigure-on-reset.
* server side: ``ProbeFacade`` adds ``probe.*`` RPC methods to RPent's env
  server and forwards them to the worker over the worker's own pipe
  (``env_call`` with ``target="self"``).

Nothing here changes RPent's sources or the primitives the agent calls.
"""

from __future__ import annotations

import functools
import threading
from typing import Any

import numpy as np

# --------------------------------------------------------------------------
# worker side
# --------------------------------------------------------------------------


class _Recorder:
    """Per-substep log inside the simulator subprocess."""

    def __init__(self, rob: Any) -> None:
        self.rob = rob
        self.enabled = False
        self.tracked: list[str] = []
        self.sub = 0  # global substep counter, never reset
        self.markers: list[tuple[str, int, float]] = []
        self._gcache: dict = {}
        self.clear()

    def _model(self):
        return self.rob.sim.model._model

    def _data(self):
        return self.rob.sim.data._data

    def _body_name(self, bid: int) -> str:
        import mujoco

        return mujoco.mj_id2name(self._model(), mujoco.mjtObj.mjOBJ_BODY, int(bid)) or f"body{bid}"

    def group_of_body(self, bid: int) -> str:
        """Map a body id to a tracked-object name, 'robot', or a root body name."""
        m = self._model()
        key = (id(m), int(bid))
        if key in self._gcache:
            return self._gcache[key]
        b = int(bid)
        out = None
        while True:
            name = self._body_name(b)
            for t in self.tracked:
                if name == t or name.startswith(t):
                    out = t
                    break
            if out:
                break
            if name.startswith(("robot0", "gripper0", "mount0")):
                out = "robot"
                break
            parent = int(m.body_parentid[b])
            if parent == b or parent == 0:
                out = self._body_name(int(bid))
                break
            b = parent
        self._gcache[key] = out
        return out

    def clear(self) -> None:
        self.t: list[float] = []
        self.sub_idx: list[int] = []
        self.pos: dict[str, list] = {}
        self.quat: dict[str, list] = {}
        self.hand: list = []
        self.contacts: list[tuple[int, str, str, float, int]] = []

    def body_ids(self) -> dict[str, int]:
        import mujoco

        out = {}
        m = self._model()
        for name in self.tracked:
            for cand in (name + "_main", name):
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand)
                if bid >= 0:
                    out[name] = bid
                    break
        return out

    def _hand_body(self) -> int:
        import mujoco

        m = self._model()
        for cand in ("robot0_right_hand", "gripper0_right_gripper", "robot0_link7"):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand)
            if bid >= 0:
                return bid
        return 0

    def after_substep(self) -> None:
        self.sub += 1
        if not self.enabled:
            return
        import mujoco

        d = self._data()
        m = self._model()
        self.t.append(float(d.time))
        self.sub_idx.append(self.sub)
        for name, bid in self.body_ids().items():
            self.pos.setdefault(name, []).append(d.xpos[bid].copy())
            self.quat.setdefault(name, []).append(d.xquat[bid].copy())
        self.hand.append(d.xpos[self._hand_body()].copy())
        if d.ncon:
            agg: dict[tuple[str, str], list] = {}
            f6 = np.zeros(6)
            tracked = set(self.tracked)
            for i in range(int(d.ncon)):
                c = d.contact[i]
                ga = self.group_of_body(m.geom_bodyid[c.geom1])
                gb = self.group_of_body(m.geom_bodyid[c.geom2])
                if ga == gb or not (ga in tracked or gb in tracked):
                    continue
                mujoco.mj_contactForce(m, d, i, f6)
                key = tuple(sorted((ga, gb)))
                slot = agg.setdefault(key, [0.0, 0])
                slot[0] += abs(float(f6[0]))
                slot[1] += 1
            for (ga, gb), (fn, n) in agg.items():
                self.contacts.append((self.sub, ga, gb, fn, n))

    def read(self, clear: bool = True) -> dict:
        out = {
            "t": np.asarray(self.t),
            "sub": np.asarray(self.sub_idx),
            "pos": {k: np.asarray(v) for k, v in self.pos.items()},
            "quat": {k: np.asarray(v) for k, v in self.quat.items()},
            "hand": np.asarray(self.hand),
            "contacts": list(self.contacts),
            "markers": list(self.markers),
            "tracked": list(self.tracked),
        }
        if clear:
            self.clear()
            self.markers = []
        return out


def _unwrap(env: Any) -> Any:
    rob = getattr(env, "env", env)
    while hasattr(rob, "env"):
        rob = rob.env
    return rob


def install(env: Any) -> None:
    """Hook one freshly built libero OffScreenRenderEnv (runs in the worker)."""
    rob = _unwrap(env)
    rec = _Recorder(rob)
    orig = rob._update_observables

    def hooked(*a: Any, **k: Any):
        r = orig(*a, **k)
        rec.after_substep()
        return r

    rob._update_observables = hooked
    env._probe = rec

    def probe_info() -> dict:
        import mujoco

        m = rec._model()
        bodies = [rec._body_name(i) for i in range(m.nbody)]
        joints = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(m.njnt)]
        return {
            "bodies": bodies,
            "objects": list(getattr(rob, "objects_dict", {}).keys()),
            "fixtures": list(getattr(rob, "fixtures_dict", {}).keys()),
            "joints": joints,
            "model_timestep": float(m.opt.timestep),
            "control_timestep": float(getattr(rob, "control_timestep", 0.0)),
            "lite_physics": bool(getattr(rob, "lite_physics", False)),
            "sub": rec.sub,
        }

    def probe_start(tracked: list[str]) -> int:
        rec.tracked = list(tracked)
        rec._gcache = {}
        rec.clear()
        rec.enabled = True
        return rec.sub

    def probe_stop() -> int:
        rec.enabled = False
        return rec.sub

    def probe_mark(label: str) -> dict:
        rec.markers.append((label, rec.sub, float(rec._data().time)))
        return {"label": label, "sub": rec.sub, "t": float(rec._data().time)}

    def probe_read(clear: bool = True) -> dict:
        return rec.read(clear=clear)

    def probe_poses(names: list[str]) -> dict:
        import mujoco

        d = rec._data()
        m = rec._model()
        out = {}
        for name in names:
            for cand in (name + "_main", name):
                bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand)
                if bid >= 0:
                    out[name] = {
                        "pos": d.xpos[bid].tolist(),
                        "quat": d.xquat[bid].tolist(),
                        "body": cand,
                    }
                    break
        return {"t": float(d.time), "sub": rec.sub, "poses": out}

    def probe_set_pose(name: str, xyz: list[float], quat: list[float] | None = None) -> dict:
        """Teleport a free-joint object, zero its velocity, forward the sim."""
        import mujoco

        m = rec._model()
        d = rec._data()
        bid = -1
        for cand in (name + "_main", name):
            bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, cand)
            if bid >= 0:
                break
        if bid < 0:
            return {"ok": False, "error": f"no body {name}"}
        jid = -1
        for j in range(m.njnt):
            if int(m.jnt_bodyid[j]) == bid and int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
                jid = j
                break
        if jid < 0:
            return {"ok": False, "error": f"{name} has no free joint"}
        qa = int(m.jnt_qposadr[jid])
        da = int(m.jnt_dofadr[jid])
        before = d.qpos[qa : qa + 7].copy()
        d.qpos[qa : qa + 3] = np.asarray(xyz, dtype=float)
        if quat is not None:
            d.qpos[qa + 3 : qa + 7] = np.asarray(quat, dtype=float)
        d.qvel[da : da + 6] = 0.0
        mujoco.mj_forward(m, d)
        return {
            "ok": True,
            "before": before.tolist(),
            "after": d.qpos[qa : qa + 7].tolist(),
            "sub": rec.sub,
            "t": float(d.time),
        }

    def probe_contact(a: str, b: str, since: int) -> dict:
        """Count contact substeps between groups a and b after substep ``since``."""
        pair = tuple(sorted((a, b)))
        n, peak = 0, 0.0
        for sub, ga, gb, fn, _n in reversed(rec.contacts):
            if sub <= since:
                break
            if tuple(sorted((ga, gb))) == pair:
                n += 1
                peak = max(peak, fn)
        return {"n": n, "peak": peak, "sub": rec.sub}

    for fn in (probe_info, probe_start, probe_stop, probe_mark, probe_read, probe_poses, probe_set_pose, probe_contact):
        setattr(env, fn.__name__, fn)


_PATCHED = False


def _patch_worker_class() -> None:
    """Make the worker's OffScreenRenderEnv install the probe on construction."""
    global _PATCHED
    if _PATCHED:
        return
    import rlinf.envs.libero.venv as v

    cls = v.OffScreenRenderEnv
    orig_init = cls.__init__

    @functools.wraps(orig_init)
    def init(self, *a: Any, **k: Any) -> None:
        orig_init(self, *a, **k)
        install(self)

    cls.__init__ = init
    _PATCHED = True


def _build(fn):
    _patch_worker_class()
    return fn()


def wrap_env_fn(fn):
    return functools.partial(_build, fn)


# --------------------------------------------------------------------------
# server side
# --------------------------------------------------------------------------


def make_facade_class(base: type) -> type:
    class ProbeFacade(base):  # type: ignore[misc, valid-type]
        def _register_rpc(self) -> None:
            super()._register_rpc()
            self._probe_lock = threading.Lock()
            for name in ("info", "start", "stop", "mark", "read", "poses", "set_pose", "contact"):
                self._rpc[f"probe.{name}"] = functools.partial(self._probe_call, f"probe_{name}")

        def _probe_call(self, method: str, *args: Any, **kwargs: Any) -> Any:
            worker = self._env.env.workers[0]
            with self._probe_lock:
                worker.parent_remote.send(
                    [
                        "env_call",
                        {"target": "self", "method": method, "args": list(args), "kwargs": kwargs},
                    ]
                )
                return worker.parent_remote.recv()

    return ProbeFacade


def serve_main() -> None:
    """Entry point mirroring ``robots/libero/env_server.py`` with the probe on."""
    import robots.libero.env_server as es
    from rlinf.envs.libero.libero_env import LiberoEnv

    orig = LiberoEnv.get_env_fns

    def patched(self):  # noqa: ANN001
        return [wrap_env_fn(f) for f in orig(self)]

    LiberoEnv.get_env_fns = patched
    es.LiberoEnvFacade = make_facade_class(es.LiberoEnvFacade)
    es.main()
