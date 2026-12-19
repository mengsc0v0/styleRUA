"""Experiment session: boots RPent's LIBERO stack with the measurement probe on.

``Session`` mirrors ``pyrualean.hosts.rpent_libero.boot`` but starts the probe
env server instead of RPent's stock one, and hands back both the agent-facing
``robo`` (the unchanged PyRUA-Lean ``LiberoRobot``) and an experimenter-only
``probe`` client.  Run with RPent's interpreter (``source /workdata/rpent/env.sh``).
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
PROBE_SERVER = HERE / "probe_env_server.py"


class Probe:
    """Experimenter-side client for the ``probe.*`` RPC methods."""

    def __init__(self, client: Any) -> None:
        self._c = client

    def info(self) -> dict:
        return self._c.call("probe.info")

    def start(self, tracked: list[str]) -> int:
        return self._c.call("probe.start", (list(tracked),))

    def stop(self) -> int:
        return self._c.call("probe.stop")

    def mark(self, label: str) -> dict:
        return self._c.call("probe.mark", (label,))

    def read(self, clear: bool = True) -> dict:
        return self._c.call("probe.read", (), {"clear": clear})

    def poses(self, names: list[str]) -> dict:
        return self._c.call("probe.poses", (list(names),))

    def contact(self, a: str, b: str, since: int) -> dict:
        return self._c.call("probe.contact", (a, b, int(since)))

    def set_pose(self, name: str, xyz: list[float], quat: list[float] | None = None) -> dict:
        return self._c.call("probe.set_pose", (name, list(xyz), quat))


def _install_probe_spawn(holder: dict) -> None:
    """Make RPent's LIBERO spec launch the probe env server."""
    from pyrualean.hosts.common import resolve_rpent_root

    resolve_rpent_root(None)
    import robots.libero.robot_spec as rs
    from rpent.utils.config import get_libero_type
    from rpent.utils.daemon import pick_free_port
    from rpent.utils.rpc.http_rpc import HttpRpcClient

    def spawn(args: Any, output_dir: Path):  # noqa: ANN001
        host, port = "127.0.0.1", pick_free_port()
        daemon = rs.ProcessDaemon(
            name="env_server",
            cmd=[
                sys.executable,
                str(PROBE_SERVER),
                "--suite", args.suite,
                "--task", str(args.task),
                "--seed", str(args.seed),
                "--max-episode-steps", str(args.max_episode_steps),
                "--transport", "http",
                "--host", host,
                "--port", str(port),
                "--parent-watch",
                *rs._cuda_args(args),
            ],
            env_overrides={
                "LIBERO_TYPE": args.libero_type or get_libero_type(),
                "MUJOCO_GL": "egl",
                "ROBOT_PLATFORM": "LIBERO",
            },
            log_path=str(Path(output_dir) / "env_server.log"),
        )
        daemon.start()
        client = HttpRpcClient(f"http://{host}:{port}")
        holder["client"] = client
        return daemon, client

    rs._spawn_env_server = spawn


class Session:
    def __init__(
        self,
        suite: str,
        task: int,
        seed: int,
        out_dir: str | Path,
        *,
        cuda_device: int = 0,
        env_only: bool = False,
        max_episode_steps: int = 10000,
    ) -> None:
        from pyrualean.hosts.rpent_libero import Cell

        self.cell = Cell(
            suite=suite,
            task=task,
            seed=seed,
            max_episode_steps=max_episode_steps,
            cuda_device=cuda_device,
        )
        self.out_dir = Path(out_dir)
        self.env_only = env_only
        self.toolkit: Any = None
        self.daemons: list[Any] = []
        self.robo: Any = None
        self.probe: Probe | None = None
        self.backend: Any = None
        self.ledger: Any = None
        self.card: Any = None

    def __enter__(self) -> "Session":
        from pyrualean._backend import Ledger
        from pyrualean.hosts.common import RpentBackend
        from pyrualean.hosts.rpent_libero import boot, dump_card
        from pyrualean.libero import LiberoRobot

        holder: dict = {}
        _install_probe_spawn(holder)
        t0 = time.perf_counter()
        self.toolkit, self.daemons = boot(self.cell, self.out_dir, env_only=self.env_only)
        self.startup_s = time.perf_counter() - t0
        self.probe = Probe(holder["client"])
        self.backend = RpentBackend(self.toolkit)
        self.card = dump_card(self.toolkit, self.cell, self.out_dir)
        self.ledger = Ledger()
        self.robo = LiberoRobot(self.backend, ledger=self.ledger)
        return self

    def solved(self) -> bool:
        return bool(self.toolkit.solved())

    def __exit__(self, *exc: Any) -> None:
        with contextlib.suppress(Exception):
            self.ledger.write_jsonl(self.out_dir / "calls.jsonl")
        with contextlib.suppress(Exception):
            self.toolkit.close()
        for daemon in reversed(self.daemons):
            with contextlib.suppress(Exception):
                daemon.stop()


def dump_json(path: str | Path, obj: Any) -> None:
    def default(o: Any):
        import numpy as np

        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))

    Path(path).write_text(json.dumps(obj, indent=1, default=default), encoding="utf-8")
