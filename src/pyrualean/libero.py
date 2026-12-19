# Copyright 2026 PyRUA-Lean Contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0

"""LIBERO robot API for code policies.

Every public method of :class:`LiberoRobot` maps 1:1 onto one RPent LIBERO
primitive (the same scripted OSC servos, the same frozen Pi0.5 VLA calls and
the same SAM3 / back-projection helpers that RPent's tool-calling agent uses).
The difference is the calling convention: a policy is an ordinary Python
program that calls these methods and branches on their typed return values,
instead of a language model emitting one tool call per turn.

The docstrings in this module are the model-facing documentation: the prompt
is generated from them (see :mod:`pyrualean.prompt`), so keep them accurate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, ClassVar

from ._backend import ToolError
from ._robot import RobotBase
from .robots import RobotAdapter

# Largest planar move RPent allows in one servo call; longer traversals flip
# the OSC controller's IK and corrupt the run, so the library refuses them.
MAX_PLANAR_MOVE_M = 0.30


# ---------------------------------------------------------------------------
# Result types (returned to the policy; all fields are plain Python values)
# ---------------------------------------------------------------------------


def _quat_to_matrix(q: Sequence[float]) -> list[list[float]]:
    x, y, z, w = (float(v) for v in q)
    return [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]


@dataclass(frozen=True)
class State:
    """Proprioceptive snapshot of the robot at one recorded step.

    step: index of the recorded step (0 = initial scene).
    task: the task instruction given by the benchmark (authoritative).
    eef_pos: end-effector (gripper) position [x, y, z] in the world frame, metres.
    eef_quat: end-effector orientation quaternion [x, y, z, w].
    gripper_qpos: the two finger joint positions.
    gripper_opening: finger separation proxy, |q0| + |q1|.  About 0.08 when
        fully open, about 0.0 when closed on nothing; roughly 0.01-0.05 means
        the fingers closed on an object.
    object_names: names of the movable objects in the scene (no poses).
    terminated: the benchmark's success predicate has fired.
    truncated: the simulator step budget is exhausted.
    """

    step: int
    task: str
    eef_pos: tuple[float, float, float]
    eef_quat: tuple[float, float, float, float]
    gripper_qpos: tuple[float, float]
    gripper_opening: float
    object_names: tuple[str, ...]
    terminated: bool
    truncated: bool

    @property
    def eef_yaw(self) -> float:
        """World-frame yaw of the gripper in radians (as used by rotate_wrist)."""
        m = _quat_to_matrix(self.eef_quat)
        return math.atan2(m[1][0], m[0][0])

    @property
    def eef_pitch(self) -> float:
        """Gripper tilt in radians (0 = pointing straight down; see rotate_pitch)."""
        m = _quat_to_matrix(self.eef_quat)
        return math.atan2(m[1][2], -m[2][2])


@dataclass(frozen=True)
class Move:
    """Outcome of ``move_to``.

    target_xyz: the commanded target.
    final_eef_pos: where the gripper actually stopped.
    final_dist_m: distance between the two, metres.
    reached: ``final_dist_m <= tol``.  False means the servo stalled (IK limit,
        collision, or step budget) - re-plan instead of assuming you arrived.
    steps_used / max_steps: simulator steps consumed / allowed.
    terminated / truncated: episode flags after the move.
    peak_step_mm: largest commanded travel in one step (mm).
    watch: with ``watch=True`` and an object in the fingers, what the grip
        check saw while moving: ``held`` (the object), ``lifted_at_step``
        (step it came clear of its support; 0 = already airborne, None =
        never), ``slip_mm`` (slip in the fingers during the call),
        ``slowdowns`` (times slip halved the speed), ``force_n`` (grip force
        target at the end, raised 1.5x per slowdown under force control),
        ``lost`` (it left the fingers: the motion stopped there).  None
        otherwise.
    guard: with ``guard_n > 0``, ``stopped`` (an unexpected contact stopped
        the motion), ``step``, ``reason`` (``"hand"``: the gripper pressed on
        something other than the held object; ``"held_object"``: the lifted
        object pushed on something) and ``force_n``.  None otherwise.
    """

    target_xyz: tuple[float, float, float]
    final_eef_pos: tuple[float, float, float]
    final_dist_m: float
    reached: bool
    steps_used: int
    max_steps: int
    terminated: bool
    truncated: bool
    peak_step_mm: float = 0.0
    watch: dict[str, Any] | None = None
    guard: dict[str, Any] | None = None


@dataclass(frozen=True)
class MovePose:
    """Outcome of ``move_pose`` (position and orientation servo).

    reached: position within ``tol`` (orientation errors are not folded in).
    final_pitch: gripper pitch after the move, radians.
    """

    final_eef_pos: tuple[float, float, float]
    final_dist_m: float
    final_pitch: float
    reached: bool
    steps_used: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Rotation:
    """Outcome of ``rotate_wrist`` / ``rotate_pitch``; angles in radians.

    reached: ``abs(final_err) <= tol``.
    """

    start: float
    target: float
    final: float
    final_err: float
    reached: bool
    steps_used: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Gripper:
    """Outcome of ``set_gripper``: the command that was held and for how long."""

    gripper: float
    steps: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Release:
    """Outcome of ``release``.

    peak_gripper_opening: widest finger separation seen while opening.
    terminated: True if letting go satisfied the task predicate.
    """

    steps_used: int
    start_gripper_opening: float
    peak_gripper_opening: float
    final_gripper_opening: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Grasp:
    """Outcome of ``grasp``.

    contact: a finger touched something before the fingers closed fully.
    contact_step: env step (within this call) of the first contact.
    settled: the larger finger force held within 15% of ``target_n`` for 5 steps.
    force_n: (left, right) finger normal force (N) when the call returned.
    peak_n: (left, right) highest finger normal force (N) during the call.
    """

    target_n: float
    contact: bool
    contact_step: int | None
    settled: bool
    force_n: tuple[float, float]
    peak_n: tuple[float, float]
    steps_used: int
    gripper_opening: float
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Place:
    """Outcome of ``place``.

    contact: the object touched down (its support force reached the threshold).
    dropped: the object left the fingers during the descent.
    blocked: the gripper would reach something before the object touched
        down; it stopped short of it (or lifted off it) and released nothing.
    blocked_by: what the gripper ran into (e.g. ``"basket_1"``), or None.
    hand_force_at_block_n: how hard the gripper pressed on it when it stopped.
    drop_if_released_m: when blocked, how far the object would fall if
        released there (None otherwise).
    shift_m: (dx, dy) sideways shift ``place`` made first so the object, not
        the gripper, lands first; (0, 0) when none was needed or none helped.
    descended_m: how far the gripper went down before stopping.
    support_at_contact_n: support force on the object when the descent stopped.
    support_peak_n: highest support force during the call (the set-down impact).
    released: the gripper was opened (only after a touch-down).
    tip_risk: ``guard_tip`` refused: the object would tip or slide if released
        where it touches down; nothing moved.
    landing_stable: the prediction behind it, made before the descent from the
        collision geometry (None when there is nothing below within 0.3 m):
        whether the object, released where it first touches down, stays put
        (its centre of mass is over the corners that rest on something).
    com_margin_mm: how far the centre of mass lies inside that support area
        (negative: outside, it tips over that edge; None: no corner rests).
    max_gap_mm: largest gap under a corner of its bottom face at the
        touch-down (a rim under one end leaves the other end in the air).
    support_on: what it would rest on.
    hand_first: (``preview``) the gripper would touch something (``blocked_by``)
        before the object touches down: ``place`` would stop short.
    object_drop_m: (``preview``) how far the object is above where it would
        first touch down.
    """

    contact: bool
    dropped: bool
    blocked: bool
    blocked_by: str | None
    hand_force_at_block_n: float
    descended_m: float
    support_at_contact_n: float
    support_peak_n: float
    released: bool
    steps_used: int
    final_eef_pos: tuple[float, float, float]
    terminated: bool
    truncated: bool
    drop_if_released_m: float | None = None
    shift_m: tuple[float, float] = (0.0, 0.0)
    tip_risk: bool = False
    landing_stable: bool | None = None
    com_margin_mm: float | None = None
    max_gap_mm: float | None = None
    support_on: str | None = None
    hand_first: bool | None = None
    object_drop_m: float | None = None


@dataclass(frozen=True)
class GripForce:
    """Finger contact force the simulator measured during the latest motion call.

    mode: ``"force"`` while a ``grasp`` force target is active, else ``"stock"``.
    target_n: the active force target (None in stock mode).
    force_n: (left, right) finger normal force (N) at the end of that call.
    peak_n: (left, right) highest finger normal force (N) during that call.
    touching: a finger touches a non-robot object.
    opening_m: finger separation (m).
    held: the object the fingers press on at the end of the call (None if none).
    held_at_start: the object they pressed on when the call began.
    slip_mm: largest displacement (mm) of the held object relative to the
        gripper during the call.  A firm hold shows a few mm of settling; an
        object left behind while the gripper rises shows the rise.
    object: the held or last-held object (what ``support_*`` refer to).
    support_n: normal force (N) between that object and anything other than
        the robot at the end of the call (its weight when resting free).
    support_peak_n: highest such force during the call - the impact of
        setting it down, of a drop after release, or of a collision.
    weight_n: that object's weight (N).
    in_hand_m: in-hand pose sensing - while holding, the held object's centre
        minus the gripper position ``eef_pos`` (world axes, m), so the object
        sits at ``eef_pos + in_hand_m``; None while nothing is held.
    tilt_deg: the held object's tilt from upright (deg); None while nothing
        is held.
    """

    mode: str
    target_n: float | None
    force_n: tuple[float, float]
    peak_n: tuple[float, float]
    touching: bool
    opening_m: float
    held: str | None = None
    held_at_start: str | None = None
    slip_mm: float = 0.0
    object: str | None = None
    support_n: float = 0.0
    support_peak_n: float = 0.0
    weight_n: float | None = None
    in_hand_m: tuple[float, float, float] | None = None
    tilt_deg: float | None = None


@dataclass(frozen=True)
class Pick:
    """Outcome of ``pi0_pick``.

    success: the VLA's lift heuristic fired (descended, then rose by
        ``lift_thresh`` with the fingers closed on something).  It is a hint,
        not proof: confirm with ``state().gripper_opening`` and the wrist image.
    chunks_used / max_chunks: VLA action chunks consumed / allowed.
    peak_lift_m: how far the gripper rose after its lowest point.
    min_gripper_opening / final_gripper_opening: finger separation statistics.
    terminated: the task predicate fired during the pick.
    diagnostics: raw threshold bookkeeping from the primitive.
    """

    success: bool
    chunks_used: int
    max_chunks: int
    peak_lift_m: float
    min_gripper_opening: float
    final_gripper_opening: float
    terminated: bool
    truncated: bool
    diagnostics: dict[str, Any]


@dataclass(frozen=True)
class Contact:
    """Outcome of ``pi0_doubled``.

    success: mirrors ``terminated`` only.  For an intermediate contact skill
        (knob, drawer, door) ``False`` does not mean the contact failed;
        inspect the state or an image.
    """

    success: bool
    chunks_used: int
    max_chunks: int
    terminated: bool
    truncated: bool


@dataclass(frozen=True)
class Segment:
    """Outcome of ``segment``.

    found: a mask above ``min_score`` was produced.
    world_xyz: median world coordinate of the mask (surface point, metres), or
        None when not found / no valid depth.
    score: SAM3 confidence in [0, 1] (brand nouns score ~0.05, colour+shape
        phrases ~0.7).
    box: mask bounding box as reported by SAM3, or None.
    overlay_artifact: name of the saved overlay image (``artifact()`` loads it).
    error: why nothing was found, or None.
    center_xyz: the object's centre: x/y midpoint of the mask's top 1 cm (a
        bowl's rim, a plate's face), z its top.  Unlike ``world_xyz`` it is
        not pulled towards the side facing the camera; aim at it.
    """

    found: bool
    world_xyz: tuple[float, float, float] | None
    score: float | None
    box: Any
    camera: str
    step: int
    overlay_artifact: str | None
    error: str | None
    center_xyz: tuple[float, float, float] | None = None


@dataclass(frozen=True)
class BackProjection:
    """Outcome of ``back_project``: the world point under one pixel."""

    world_xyz: tuple[float, float, float]
    pixel: tuple[int, int]
    camera: str
    resolution: str
    step: int
    image_size: tuple[int, int]


@dataclass(frozen=True)
class RegionCenter:
    """Outcome of ``region_center``.

    center_xyz: midpoint of the region's world x/y extent with median z.
    median_xyz: per-axis median of the same pixels.
    n_valid: pixels that survived the depth and z-band filters.
    """

    center_xyz: tuple[float, float, float]
    median_xyz: tuple[float, float, float]
    n_valid: int
    camera: str
    step: int


RESULT_TYPES: tuple[type, ...] = (
    State,
    Move,
    MovePose,
    Rotation,
    Gripper,
    Release,
    Grasp,
    Place,
    GripForce,
    Pick,
    Contact,
    Segment,
    BackProjection,
    RegionCenter,
)

STATEFUL_TOOLS = frozenset(
    {
        "move_to",
        "move_pose",
        "rotate_wrist",
        "rotate_pitch",
        "set_gripper",
        "grasp",
        "place",
        "release",
        "pi0_pick",
        "pi0_doubled",
    }
)


def _xyz(value: Sequence[float], name: str = "xyz") -> tuple[float, float, float]:
    try:
        vals = tuple(float(v) for v in value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be three numbers, got {value!r}") from exc
    if len(vals) != 3 or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{name} must be three finite numbers, got {value!r}")
    return vals  # type: ignore[return-value]


def _tuple3(value: Any) -> tuple[float, float, float] | None:
    if value is None:
        return None
    vals = tuple(float(v) for v in value)
    if len(vals) != 3:
        return None
    return vals  # type: ignore[return-value]


def _pair(value: Any) -> tuple[float, float]:
    vals = tuple(float(v) for v in (value or (0.0, 0.0)))
    return (vals[0], vals[1]) if len(vals) == 2 else (0.0, 0.0)


def _gripper(value: float) -> float:
    try:
        g = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("gripper must be -1 (open) or +1 (close)") from exc
    if not -1.0 <= g <= 1.0:
        raise ValueError("gripper must be within [-1, +1]: -1 opens, +1 closes")
    return g


# ---------------------------------------------------------------------------
# The robot
# ---------------------------------------------------------------------------


class LiberoRobot(RobotBase):
    """A LIBERO tabletop Franka arm with a two-finger gripper.

    World frame: x/y span the table, z is up, units are metres and radians.
    The arm starts at a home pose above the table, gripper open and pointing
    down.  Motion calls block until the primitive finishes and return a typed
    result describing what actually happened; nothing is queued.

    Gripper commands are floats: ``LiberoRobot.OPEN`` (-1) opens,
    ``LiberoRobot.CLOSE`` (+1) closes and keeps holding.  Every motion call
    takes a ``gripper`` argument that is *held for the whole motion*; carrying
    an object with the default ``gripper=-1`` silently drops it.

    ``+1`` always squeezes with the full ~20 N.  ``grasp(force_n)`` instead
    closes with a regulated finger force (continuous, up to 20 N); while it is
    active, motions with ``gripper=+1`` keep that force and ``-1`` / ``release``
    end it.  ``grip_state()`` reports the finger forces of the latest motion,
    plus contact telemetry a fingertip tactile array and wrist force sensor
    would give: which object is held, how far it slipped in the fingers, and
    the peak contact force between it and its support (placement impact).

    Perception is camera based: the scene is observed through a fixed
    ``agentview`` camera (global layout) and a ``wrist`` camera (close range).
    Object poses are never given; use ``segment`` / ``back_project`` on the
    recorded images to obtain world coordinates.
    """

    OPEN: float = -1.0
    CLOSE: float = 1.0
    _last_grip: dict[str, Any] | None = None

    NAME: ClassVar[str] = "libero"
    CAMERAS: ClassVar[tuple[str, ...]] = ("agentview", "wrist")
    IMAGE_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {
        ("agentview", "high"): "agentview_high.png",
        ("agentview", "low"): "agentview.png",
        ("wrist", "high"): "wrist_high.png",
        ("wrist", "low"): "wrist.png",
    }
    WORLD_MAP_ARTIFACTS: ClassVar[dict[tuple[str, str], str]] = {
        ("agentview", "high"): "agentview_world_high.npz",
        ("agentview", "low"): "agentview_world.npz",
        ("wrist", "high"): "wrist_world_high.npz",
        ("wrist", "low"): "wrist_world.npz",
    }
    ON_MOTION_IMAGES: ClassVar[tuple[str, ...]] = ("agentview_high.png", "wrist_high.png")
    STATEFUL_TOOLS: ClassVar[frozenset[str]] = STATEFUL_TOOLS
    #: The frozen Pi0.5 skills (hidden and refused under the no-VLA primitive set).
    VLA_PRIMITIVES: ClassVar[tuple[str, ...]] = ("pi0_pick", "pi0_doubled")

    # -- observation --------------------------------------------------------

    @property
    def task(self) -> str:
        """The task instruction, e.g. ``"put the bowl on the plate"``."""
        return self._current_state().task

    @property
    def done(self) -> bool:
        """True once the benchmark's success predicate has fired (sticky)."""
        return self._done or bool(self._backend.solved())

    def state(self, step: int = -1) -> State:
        """Read the recorded proprioceptive state.

        Args:
            step: recorded step to read; ``-1`` is the latest, ``0`` the
                initial scene.  A new step is recorded after every motion call.
        Returns:
            State with gripper position, orientation, finger opening, the
            object names and the episode flags.
        """
        payload = self._readonly("view_env_state", {"step": int(step)})
        state = self._state_from_envelope(payload)
        if step == -1:
            self._last_state = state
        return state

    def image(self, camera: str = "agentview", *, resolution: str = "high", step: int = -1) -> Any:
        """Load a recorded camera image as a ``numpy`` uint8 array (H, W, 3), RGB.

        Args:
            camera: ``"agentview"`` (fixed global view, best for identifying
                objects and layout) or ``"wrist"`` (camera on the gripper,
                best for close-range geometry).
            resolution: ``"high"`` (1024x1024) or ``"low"`` (256x256).  Pixel
                coordinates are (row, col) with row 0 at the top and col 0 at
                the left; pass the same resolution to ``back_project``.
            step: recorded step, ``-1`` = latest.
        """
        return super().image(camera, resolution=resolution, step=step)

    def world_map(
        self, camera: str = "agentview", *, resolution: str = "high", step: int = -1
    ) -> Any:
        """Load the per-pixel world coordinates of a recorded image.

        Returns a ``numpy`` float array (H, W, 3): ``world_map[row, col]`` is
        the [x, y, z] of the surface seen at that pixel (zeros / non-finite
        where depth is invalid).  This is what ``back_project`` reads; load it
        when you want to reason about many pixels at once.
        """
        return super().world_map(camera, resolution=resolution, step=step)

    def show(self, camera: str = "agentview") -> None:
        """Attach the current image of ``camera`` to the feedback of this turn.

        Images are not returned automatically; call ``show("agentview")`` or
        ``show("wrist")`` when *you* (the author) need to look at the scene
        before writing the next turn.  Costs tokens: look only when a
        decision depends on it.
        """
        super().show(camera)

    def artifact(self, name: str, *, step: int = -1) -> bytes:
        """Return the raw bytes of a recorded artifact (advanced).

        Names include ``agentview_high.png``, ``wrist_high.png``,
        ``agentview_depth.npz`` and the ``overlay_artifact`` of a ``segment``.
        """
        return super().artifact(name, step=step)

    def camera_meta(self, camera: str = "agentview", *, step: int = -1) -> dict[str, Any]:
        """Return the camera calibration metadata (intrinsics/extrinsics) as a dict."""
        payload = self._readonly("view_camera_meta", {"camera": camera, "step": int(step)})
        meta = payload.get("camera_meta")
        return dict(meta) if isinstance(meta, dict) else {}

    def segment(
        self,
        prompt: str | None = None,
        *,
        camera: str = "agentview",
        point: tuple[int, int] | None = None,
        min_score: float = 0.2,
        step: int = -1,
    ) -> Segment:
        """Locate an object with SAM3 on a recorded image and return its world position.

        Give exactly one of ``prompt`` (a short visual description) or
        ``point`` (a positive pixel ``(row, col)`` in the high-resolution
        image).  The top-ranked mask is projected through the world map, so
        ``world_xyz`` is the object's visible *surface* median: use its x/y for
        a target and pick z from the object's resting height.

        Args:
            prompt: colour + shape + relation, e.g. ``"the black bowl on the
                stove"``.  Brand or internal names (``"akita"``,
                ``"alphabet soup"``) score badly; describe what it looks like.
            camera: ``"agentview"`` for global identity, ``"wrist"`` for
                refinement once the gripper is 15-20 cm above the target.
            point: alternative to ``prompt``; a pixel on the object.
            min_score: reject masks below this confidence.
            step: recorded step whose image to use (``-1`` = latest).
        Returns:
            Segment; check ``found`` before using ``world_xyz``.
        """
        kwargs: dict[str, Any] = {
            "camera": camera,
            "step": int(step),
            "min_score": float(min_score),
        }
        if prompt is not None:
            kwargs["prompt"] = str(prompt)
        if point is not None:
            kwargs["point"] = [int(point[0]), int(point[1])]
        payload = self._readonly("segment", kwargs, allow_error_key="found")
        return Segment(
            found=bool(payload.get("found")),
            world_xyz=_tuple3(payload.get("world_xyz")),
            score=(float(payload["score"]) if payload.get("score") is not None else None),
            box=payload.get("box"),
            camera=str(payload.get("camera", camera)),
            step=int(payload.get("step", step)),
            overlay_artifact=payload.get("overlay_artifact"),
            error=(str(payload["error"]) if payload.get("error") else None)
            or (str(payload["world_error"]) if payload.get("world_error") else None),
            center_xyz=_tuple3(payload.get("center_xyz")),
        )

    def back_project(
        self,
        row: int,
        col: int,
        *,
        camera: str = "agentview",
        resolution: str = "high",
        step: int = -1,
    ) -> BackProjection:
        """Return the world [x, y, z] of the surface seen at pixel ``(row, col)``.

        The pixel must come from the same camera and resolution as requested
        (``image(camera, resolution=...)``).  Sample several pixels firmly on
        an object's top surface and take the median; pixels on thin rims,
        edges or the gap to the table hit the background metres away.

        Raises:
            ToolError: pixel out of bounds or no valid depth at that pixel.
        """
        payload = self._readonly(
            "back_project",
            {
                "row": int(row),
                "col": int(col),
                "camera": camera,
                "resolution": resolution,
                "step": int(step),
            },
        )
        xyz = _tuple3(payload.get("world_xyz"))
        if xyz is None:
            raise ToolError("back_project", "no world_xyz in result", payload)
        pixel = payload.get("pixel", [row, col])
        size = payload.get("image_size", [0, 0])
        return BackProjection(
            world_xyz=xyz,
            pixel=(int(pixel[0]), int(pixel[1])),
            camera=str(payload.get("camera", camera)),
            resolution=str(payload.get("resolution", resolution)),
            step=int(payload.get("step", step)),
            image_size=(int(size[0]), int(size[1])),
        )

    def region_center(
        self,
        row_range: tuple[int, int],
        col_range: tuple[int, int],
        *,
        camera: str = "agentview",
        resolution: str = "high",
        z_min: float | None = None,
        z_max: float | None = None,
        step: int = -1,
    ) -> RegionCenter:
        """Return the world centre of a pixel window (e.g. a container cavity).

        Uses the midpoint of the window's world x/y extent rather than a
        median, which is biased towards a rim or edge.  ``z_min`` / ``z_max``
        keep only pixels inside a world-z band (e.g. the basket floor).

        Raises:
            ToolError: empty window or too few valid pixels.
        """
        kwargs: dict[str, Any] = {
            "row_range": [int(row_range[0]), int(row_range[1])],
            "col_range": [int(col_range[0]), int(col_range[1])],
            "camera": camera,
            "resolution": resolution,
            "step": int(step),
        }
        if z_min is not None:
            kwargs["z_min"] = float(z_min)
        if z_max is not None:
            kwargs["z_max"] = float(z_max)
        payload = self._readonly("back_project", kwargs)
        center = _tuple3(payload.get("center_xyz"))
        median = _tuple3(payload.get("median_xyz"))
        if center is None or median is None:
            raise ToolError("back_project", "no region centre in result", payload)
        return RegionCenter(
            center_xyz=center,
            median_xyz=median,
            n_valid=int(payload.get("n_valid", 0)),
            camera=str(payload.get("camera", camera)),
            step=int(payload.get("step", step)),
        )

    # -- scripted motion ----------------------------------------------------

    def move_to(
        self,
        xyz: list[float],
        gripper: float = -1.0,
        *,
        tol: float = 0.012,
        step_clip: float = 0.025,
        max_steps: int = 80,
        target_yaw: float | None = None,
        yaw_step_clip: float = 0.10,
        action_scale: float = 0.05,
        via: list[list[float]] | None = None,
        accel_mm: float = 0.0,
        watch: bool = False,
        lift_clip: float = 0.01,
        slip_mm: float = 2.0,
        guard_n: float = 0.0,
    ) -> Move:
        """Servo the gripper to a world-frame position, holding its orientation.

        Args:
            xyz: target [x, y, z] in metres.  One call may move at most
                0.30 m in the x/y plane; longer traversals raise ValueError -
                split them into 2-3 waypoints at carrying height.
            gripper: -1 open, +1 close; held during the whole motion.
            tol: stop when within this distance (m).
            step_clip: per-step travel cap (m): 0.025 empty/box, 0.015 cans,
                0.012 tall bottles or fine approaches.
            max_steps: simulator step budget.
            target_yaw: optional world yaw (rad) to servo simultaneously.
            yaw_step_clip: per-step yaw cap (rad) when ``target_yaw`` is set.
            action_scale: OSC action scale; leave at the default.
            via: waypoints passed on the way to ``xyz`` without stopping
                (the next one takes over within 3 cm); each leg may move at
                most 0.30 m in x/y.
            accel_mm: > 0 ramps the per-step travel up by this many mm per
                step and brakes in time to stop at ``xyz``, up to
                ``step_clip`` (then a vector norm, max 0.05).  0: plain servo.
            watch: verify the grip while moving (only when an object is held
                at the start): travel stays under ``lift_clip`` until the
                object is clear of its support, every further ``slip_mm`` of
                slip halves the speed (and raises a ``grasp`` force 1.5x),
                and losing the object stops the motion.  See ``Move.watch``.
            lift_clip: per-step travel cap until lift-off (m).
            slip_mm: slip in the fingers that triggers a slowdown (mm).
            guard_n: > 0 stops at the first unexpected contact above this
                force (N; 1.0 is a light touch): the gripper pressing on
                anything but the held object, or the lifted object bumping
                into something.  See ``Move.guard``.  Leave 0 for moves that
                must touch (descending onto the target, setting down).
        Returns:
            Move; check ``reached`` - a stalled servo returns normally.
        """
        target = _xyz(xyz)
        legs = [_xyz(p, "via") for p in (via or [])] + [target]
        start = self._current_state().eef_pos
        for a, b in zip([start, *legs], legs, strict=False):
            self._check_planar_move(b, a)
        if not 0.0 <= float(accel_mm) <= 20.0:
            raise ValueError(f"accel_mm must be in [0, 20] mm per step, got {accel_mm!r}")
        kwargs: dict[str, Any] = {
            "xyz": list(target),
            "gripper": _gripper(gripper),
            "tol": float(tol),
            "step_clip": float(step_clip),
            "max_steps": int(max_steps),
            "action_scale": float(action_scale),
        }
        if target_yaw is not None:
            kwargs["target_yaw"] = float(target_yaw)
            kwargs["yaw_step_clip"] = float(yaw_step_clip)
        if via:
            kwargs["via"] = [list(p) for p in legs[:-1]]
        if accel_mm:
            kwargs["accel_mm"] = float(accel_mm)
        if watch:
            kwargs.update(watch=True, lift_clip=float(lift_clip), slip_mm=float(slip_mm))
        if guard_n:
            kwargs["guard_n"] = float(guard_n)

        def build(p: dict[str, Any]) -> Move:
            dist = float(p.get("final_dist_m", math.inf))
            return Move(
                target_xyz=_tuple3(p.get("target_xyz")) or target,
                final_eef_pos=_tuple3(p.get("final_eef_pos")) or target,
                final_dist_m=dist,
                reached=dist <= float(tol),
                steps_used=int(p.get("steps_used", 0)),
                max_steps=int(p.get("max_steps", max_steps)),
                terminated=bool(p.get("terminated")),
                truncated=bool(p.get("truncated")),
                peak_step_mm=float(p.get("peak_step_mm") or 0.0),
                watch=p.get("watch"),
                guard=p.get("guard"),
            )

        return self._stateful("move_to", kwargs, build)

    def move_pose(
        self,
        xyz: list[float],
        *,
        target_pitch: float | None = None,
        target_yaw: float | None = None,
        gripper: float = -1.0,
        step_clip: float = 0.02,
        pitch_step: float = 0.08,
        yaw_step: float = 0.08,
        tol: float = 0.012,
        ori_tol: float = 0.05,
        max_steps: int = 150,
        action_scale: float = 0.05,
    ) -> MovePose:
        """Servo position and wrist orientation (pitch/yaw) at the same time.

        Use it where ``move_to`` stalls short of a low or recessed target
        (cabinet fronts, microwave cavities): co-varying tilt and position
        threads the IK singularity that a fixed gripper-down servo hits.
        ``gripper`` defaults to open; pass ``+1`` when holding an object.
        """
        target = _xyz(xyz)
        self._check_planar_move(target)
        kwargs: dict[str, Any] = {
            "xyz": list(target),
            "gripper": _gripper(gripper),
            "step_clip": float(step_clip),
            "pitch_step": float(pitch_step),
            "yaw_step": float(yaw_step),
            "tol": float(tol),
            "ori_tol": float(ori_tol),
            "max_steps": int(max_steps),
            "action_scale": float(action_scale),
        }
        if target_pitch is not None:
            kwargs["target_pitch"] = float(target_pitch)
        if target_yaw is not None:
            kwargs["target_yaw"] = float(target_yaw)

        def build(p: dict[str, Any]) -> MovePose:
            dist = float(p.get("final_dist_m", math.inf))
            return MovePose(
                final_eef_pos=_tuple3(p.get("final_eef_pos")) or target,
                final_dist_m=dist,
                final_pitch=float(p.get("final_pitch", 0.0)),
                reached=dist <= float(tol),
                steps_used=int(p.get("steps_used", 0)),
                terminated=bool(p.get("terminated")),
                truncated=bool(p.get("truncated")),
            )

        return self._stateful("move_pose", kwargs, build)

    def rotate_wrist(
        self,
        *,
        target_yaw: float | None = None,
        delta_yaw: float | None = None,
        gripper: float = 1.0,
        max_steps: int = 40,
        tol: float = 0.02,
        step_clip: float = 0.10,
    ) -> Rotation:
        """Rotate the gripper about the world z axis, keeping its position.

        Give exactly one of ``target_yaw`` (absolute, rad) or ``delta_yaw``
        (relative, rad).  ``state().eef_yaw`` reports the current yaw.
        ``gripper`` defaults to +1 (keep holding).
        """
        if (target_yaw is None) == (delta_yaw is None):
            raise ValueError("give exactly one of target_yaw or delta_yaw")
        kwargs: dict[str, Any] = {
            "gripper": _gripper(gripper),
            "max_steps": int(max_steps),
            "tol": float(tol),
            "step_clip": float(step_clip),
        }
        if target_yaw is not None:
            kwargs["target_yaw"] = float(target_yaw)
        else:
            kwargs["delta_yaw"] = float(delta_yaw)  # type: ignore[arg-type]
        return self._stateful("rotate_wrist", kwargs, lambda p: self._rotation(p, "yaw", tol))

    def rotate_pitch(
        self,
        *,
        target_pitch: float | None = None,
        delta_pitch: float | None = None,
        gripper: float = 1.0,
        max_steps: int = 40,
        tol: float = 0.02,
        step_clip: float = 0.10,
    ) -> Rotation:
        """Tilt the gripper about the world x axis, keeping position and yaw.

        Pitch 0 points the gripper straight down; +pi/2 points it along world
        +y, -pi/2 along -y.  Use before threading into an opening whose front
        faces along y.  Give exactly one of ``target_pitch`` or ``delta_pitch``.
        """
        if (target_pitch is None) == (delta_pitch is None):
            raise ValueError("give exactly one of target_pitch or delta_pitch")
        kwargs: dict[str, Any] = {
            "gripper": _gripper(gripper),
            "max_steps": int(max_steps),
            "tol": float(tol),
            "step_clip": float(step_clip),
        }
        if target_pitch is not None:
            kwargs["target_pitch"] = float(target_pitch)
        else:
            kwargs["delta_pitch"] = float(delta_pitch)  # type: ignore[arg-type]
        return self._stateful("rotate_pitch", kwargs, lambda p: self._rotation(p, "pitch", tol))

    def set_gripper(self, gripper: float, steps: int = 5) -> Gripper:
        """Hold the current pose and drive the gripper for ``steps`` simulator steps.

        ``set_gripper(+1, steps=8)`` right after a successful pick firms the
        grip before carrying (use ``steps<=5`` for a laterally weak can).
        """
        kwargs = {"gripper": _gripper(gripper), "steps": int(steps)}
        return self._stateful(
            "set_gripper",
            kwargs,
            lambda p: Gripper(
                gripper=float(p.get("gripper", kwargs["gripper"])),
                steps=int(p.get("steps", steps)),
                terminated=bool(p.get("terminated")),
                truncated=bool(p.get("truncated")),
            ),
        )

    def release(self, max_steps: int = 20) -> Release:
        """Open the gripper in place for up to ``max_steps`` steps and let go.

        Returns as soon as the task predicate fires (``terminated``), so a
        successful placement usually ends the episode here.
        """
        kwargs = {"max_steps": int(max_steps)}
        return self._stateful(
            "release",
            kwargs,
            lambda p: Release(
                steps_used=int(p.get("steps_used", 0)),
                start_gripper_opening=float(p.get("start_gripper_opening", 0.0)),
                peak_gripper_opening=float(p.get("peak_gripper_opening", 0.0)),
                final_gripper_opening=float(p.get("final_gripper_opening", 0.0)),
                terminated=bool(p.get("terminated")),
                truncated=bool(p.get("truncated")),
            ),
        )

    def grasp(
        self,
        force_n: float,
        *,
        approach_mm: float = 0.5,
        build_mm: float = 0.5,
        max_steps: int = 120,
    ) -> Grasp:
        """Close the gripper in place, regulating the finger force to ``force_n`` newtons.

        The larger of the two finger normal forces is held at ``force_n``
        (0 < force_n <= 20).  The regulation persists through later motions
        whose ``gripper`` is ``+1``; ``gripper=-1`` and ``release`` end it.
        Calling ``grasp`` again while holding changes the force in place.

        Args:
            force_n: target finger normal force in newtons.
            approach_mm: finger closing speed before contact (mm per step).
            build_mm: how fast the squeeze may build after contact (mm per step).
            max_steps: simulator step budget.
        Returns:
            Grasp; check ``contact`` and ``settled``.  Too little force for
            the object's weight lets it slip - check it rose after lifting.
        """
        f = float(force_n)
        if not (math.isfinite(f) and 0.0 < f <= 20.0):
            raise ValueError(f"force_n must be in (0, 20] newtons, got {force_n!r}")
        for name, v in (("approach_mm", approach_mm), ("build_mm", build_mm)):
            if not 0.05 <= float(v) <= 5.0:
                raise ValueError(f"{name} must be in [0.05, 5] mm per step, got {v!r}")
        kwargs = {
            "force_n": f,
            "approach_mm": float(approach_mm),
            "build_mm": float(build_mm),
            "max_steps": int(max_steps),
        }

        def build(p: dict[str, Any]) -> Grasp:
            grip = p.get("grip") or {}
            return Grasp(
                target_n=float(p.get("force_n", f)),
                contact=bool(p.get("contact")),
                contact_step=None if p.get("contact_step") is None else int(p["contact_step"]),
                settled=bool(p.get("settled")),
                force_n=_pair(p.get("force_lr") or grip.get("force_n")),
                peak_n=_pair(grip.get("peak_n")),
                steps_used=int(p.get("steps_used", 0)),
                gripper_opening=float(p.get("gripper_opening", 0.0)),
                terminated=bool(p.get("terminated")),
                truncated=bool(p.get("truncated")),
            )

        return self._stateful("grasp", kwargs, build)

    def place(
        self,
        *,
        speed_mm: float = 0.6,
        max_drop_m: float = 0.12,
        contact_frac: float = 0.3,
        release: bool = True,
        release_steps: int = 15,
        retreat_m: float = 0.03,
        fast_mm: float = 4.0,
        slow_zone_m: float = 0.02,
        seek_m: float = 0.03,
        guard_tip: bool = False,
        preview: bool = False,
    ) -> Place:
        """Set the held object down softly: lower until it touches, then let go.

        Call it with the object over the spot where it should rest, at any
        height (up to ``max_drop_m`` above it).  It first measures how far
        the object and the gripper are above whatever lies below them; if the
        gripper would land first (e.g. a finger over a basket rim) it shifts
        sideways by up to ``seek_m`` to the nearest spot where the object lands
        first (``shift_m``).  It then lowers the gripper straight down, fast
        (``fast_mm`` per step) until ``slow_zone_m`` above the touch-down and
        at ``speed_mm`` per step after, until the object's support force
        reaches ``contact_frac`` of its weight, stops there and eases off any
        press, then (``release``) opens and backs off ``retreat_m`` upward.
        Only the last ``slow_zone_m`` is slow, so the touch-down is soft
        whatever the starting height.  Without a touch-down within
        ``max_drop_m`` (or if the object slips out) it stops and does not open.

        If the gripper would still reach something before the object touches
        down (``blocked``), it stops just short of it and does not open;
        ``drop_if_released_m`` is how far the object would fall if released
        there.  Then either re-grasp nearer the top of the object so it hangs
        lower below the fingers, or ``release()`` if that fall is short.

        Args:
            speed_mm: descent per simulator step near the touch-down, mm
                (0.2-10).  The arm tracks roughly a quarter of it; faster lands
                harder (on the table ~0.9 N at 0.6, ~4 N at 1.5 for a 0.25 N can).
            max_drop_m: largest descent before giving up, m.
            contact_frac: touch-down threshold as a fraction of the weight.
            release: open and retreat after the touch-down.
            release_steps: simulator steps spent opening.
            retreat_m: upward retreat after opening, m.
            fast_mm: descent per simulator step above the slow zone, mm (0.2-10).
            slow_zone_m: height above the touch-down where ``speed_mm`` takes
                over, m (0.005-0.05).
            seek_m: largest sideways shift, m (0-0.05; 0 = never shift).
            guard_tip: before moving, predict from the collision geometry
                whether the object would stay where it touches down if
                released (``landing_stable``); if not (a rim or edge under one
                end, a tilted hold) return at once with ``tip_risk`` and
                nothing moved.  Without it the prediction is only reported.
            preview: move nothing, only predict releasing from the current
                x/y: ``landing_stable`` / ``com_margin_mm`` / ``tip_risk``,
                ``hand_first`` (+ ``blocked_by``: what the gripper would hit
                first) and ``object_drop_m``.  Cheap; use it to check an aim.
        Returns:
            Place; check ``contact`` and ``released`` (``support_peak_n`` is
            the set-down impact).
        """
        if not 0.2 <= float(speed_mm) <= 10.0:
            raise ValueError(f"speed_mm must be in [0.2, 10] mm per step, got {speed_mm!r}")
        if not 0.0 < float(max_drop_m) <= 0.3:
            raise ValueError(f"max_drop_m must be in (0, 0.3] m, got {max_drop_m!r}")
        if not 0.05 <= float(contact_frac) <= 2.0:
            raise ValueError(f"contact_frac must be in [0.05, 2], got {contact_frac!r}")
        if not 0.0 <= float(retreat_m) <= 0.1:
            raise ValueError(f"retreat_m must be in [0, 0.1] m, got {retreat_m!r}")
        if not 0.2 <= float(fast_mm) <= 10.0:
            raise ValueError(f"fast_mm must be in [0.2, 10] mm per step, got {fast_mm!r}")
        if not 0.005 <= float(slow_zone_m) <= 0.05:
            raise ValueError(f"slow_zone_m must be in [0.005, 0.05] m, got {slow_zone_m!r}")
        if not 0.0 <= float(seek_m) <= 0.05:
            raise ValueError(f"seek_m must be in [0, 0.05] m, got {seek_m!r}")
        kwargs = {
            "speed_mm": float(speed_mm),
            "max_drop_m": float(max_drop_m),
            "contact_frac": float(contact_frac),
            "release": bool(release),
            "release_steps": int(release_steps),
            "retreat_m": float(retreat_m),
            "fast_mm": float(fast_mm),
            "slow_zone_m": float(slow_zone_m),
            "seek_m": float(seek_m),
        }
        if guard_tip:
            kwargs["guard_tip"] = True
        if preview:
            kwargs["preview"] = True

        def build(p: dict[str, Any]) -> Place:
            grip = p.get("grip") or {}
            landing = p.get("landing")

            def num(v: Any) -> float | None:
                return None if v is None else float(v)

            return Place(
                contact=bool(p.get("contact")),
                dropped=bool(p.get("dropped")),
                blocked=bool(p.get("blocked")),
                blocked_by=p.get("blocked_by") or (p.get("hand_on") if p.get("hand_first") else None),
                hand_force_at_block_n=float(p.get("hand_force_at_block_n") or 0.0),
                descended_m=float(p.get("descended_m", 0.0)),
                support_at_contact_n=float(p.get("support_at_contact_n", 0.0)),
                support_peak_n=float(grip.get("support_peak_n") or 0.0),
                released=bool(p.get("released")),
                steps_used=int(p.get("steps_used", 0)),
                final_eef_pos=_xyz(p.get("final_eef_pos") or (0.0, 0.0, 0.0), "final_eef_pos"),
                terminated=bool(p.get("terminated")),
                truncated=bool(p.get("truncated")),
                drop_if_released_m=None
                if p.get("drop_if_released_m") is None
                else float(p["drop_if_released_m"]),
                shift_m=_pair(p.get("shift_m")),
                tip_risk=bool(p.get("tip_risk")),
                landing_stable=None if not landing else bool(landing.get("stable")),
                com_margin_mm=None if not landing else num(landing.get("com_margin_mm")),
                max_gap_mm=None if not landing else num(landing.get("max_gap_mm")),
                support_on=None if not landing else landing.get("support_on"),
                hand_first=None if "hand_first" not in p else bool(p["hand_first"]),
                object_drop_m=num((p.get("clearance_m") or {}).get("object")) if p.get("preview") else None,
            )

        return self._stateful("place", kwargs, build)

    def grip_state(self) -> GripForce | None:
        """Finger forces measured during the latest motion call (None before any).

        Reads what that call reported; it does not step the simulator.
        """
        g = self._last_grip
        if g is None:
            return None
        return GripForce(
            mode=str(g.get("mode", "stock")),
            target_n=None if g.get("target_n") is None else float(g["target_n"]),
            force_n=_pair(g.get("force_n")),
            peak_n=_pair(g.get("peak_n")),
            touching=bool(g.get("touching")),
            opening_m=float(g.get("opening_m", 0.0)),
            held=g.get("held"),
            held_at_start=g.get("held_start"),
            slip_mm=float(g.get("slip_mm") or 0.0),
            object=g.get("object"),
            support_n=float(g.get("support_n") or 0.0),
            support_peak_n=float(g.get("support_peak_n") or 0.0),
            weight_n=None if g.get("weight_n") is None else float(g["weight_n"]),
            in_hand_m=_tuple3(g.get("in_hand_m")),
            tilt_deg=None if g.get("tilt_deg") is None else float(g["tilt_deg"]),
        )

    # -- frozen VLA skills --------------------------------------------------

    def pi0_pick(
        self,
        prompt: str,
        *,
        max_chunks: int = 24,
        lift_thresh: float = 0.05,
        gripper_closed_thresh: float = 0.06,
        gripper_open_thresh: float = 0.0,
        descent_thresh: float = 0.10,
        stop_when_held: bool = False,
    ) -> Pick:
        """Let the frozen Pi0.5 VLA perform a closed-loop grasp.

        The VLA runs ``prompt`` for up to ``max_chunks`` action chunks (each a
        short burst of steps) and stops early once the gripper has descended by
        ``descent_thresh``, closed on something (opening in
        ``[gripper_open_thresh, gripper_closed_thresh)``) and risen by
        ``lift_thresh``.  Use it for the grasp: pre-position the gripper above
        the target, keep the prompt short (``"pick up the red mug"``), use a
        modest chunk budget (20 is the usual choice) and verify the grasp from
        the lift, the gripper closure and the images; then script the carry
        and release yourself.

        ``stop_when_held=True`` stops as soon as the fingers have closed after
        the descent, before the VLA lifts or carries anything: the VLA knows
        the trained tasks and may otherwise drag the object to its
        destination on its own.  Lift it yourself (``move_to`` straight up,
        ``gripper=+1``).

        Returns:
            Pick; ``success`` is a heuristic - verify with ``state()`` and the
            wrist image before carrying.
        """
        kwargs: dict[str, Any] = {
            "prompt": str(prompt),
            "max_chunks": int(max_chunks),
            "lift_thresh": float(lift_thresh),
            "gripper_closed_thresh": float(gripper_closed_thresh),
            "gripper_open_thresh": float(gripper_open_thresh),
            "descent_thresh": float(descent_thresh),
        }
        if stop_when_held:
            kwargs["stop_when_held"] = True
        return self._stateful(
            "pi0_pick",
            kwargs,
            lambda p: Pick(
                success=bool(p.get("success")),
                chunks_used=int(p.get("chunks_used", 0)),
                max_chunks=int(p.get("max_chunks", max_chunks)),
                peak_lift_m=float(p.get("peak_lift_m", 0.0)),
                min_gripper_opening=float(p.get("min_gripper_opening", 0.0)),
                final_gripper_opening=float(p.get("final_gripper_opening", 0.0)),
                terminated=bool(p.get("terminated")),
                truncated=bool(p.get("truncated")),
                diagnostics=dict(p.get("diagnostics") or {}),
            ),
        )

    def pi0_doubled(self, prompt: str, *, max_chunks: int = 20) -> Contact:
        """Let the frozen Pi0.5 VLA perform a contact skill that is not a pick.

        For knobs, buttons, drawers, doors and short pushes (``"turn on the
        stove"``, ``"open the top drawer"``).  Runs up to ``max_chunks`` chunks
        or until the task predicate fires.  ``success`` only mirrors that
        predicate; check the state or an image to judge an intermediate step.
        """
        kwargs = {"prompt": str(prompt), "max_chunks": int(max_chunks)}
        return self._stateful(
            "pi0_doubled",
            kwargs,
            lambda p: Contact(
                success=bool(p.get("success")),
                chunks_used=int(p.get("chunks_used", 0)),
                max_chunks=int(p.get("max_chunks", max_chunks)),
                terminated=bool(p.get("terminated")),
                truncated=bool(p.get("truncated")),
            ),
        )

    # -- internals ----------------------------------------------------------

    @staticmethod
    def _rotation(p: dict[str, Any], axis: str, tol: float) -> Rotation:
        err = float(p.get("final_err", math.inf))
        return Rotation(
            start=float(p.get(f"start_{axis}", 0.0)),
            target=float(p.get(f"target_{axis}", 0.0)),
            final=float(p.get(f"final_{axis}", 0.0)),
            final_err=err,
            reached=abs(err) <= float(tol),
            steps_used=int(p.get("steps_used", 0)),
            terminated=bool(p.get("terminated")),
            truncated=bool(p.get("truncated")),
        )

    def _state_from_envelope(self, envelope: dict[str, Any]) -> State:
        raw = envelope.get("state") or {}
        pos = _tuple3(raw.get("robot0_eef_pos")) or (0.0, 0.0, 0.0)
        quat_raw = raw.get("robot0_eef_quat") or (0.0, 0.0, 0.0, 1.0)
        quat = tuple(float(v) for v in quat_raw)
        if len(quat) != 4:
            quat = (0.0, 0.0, 0.0, 1.0)
        qpos_raw = raw.get("robot0_gripper_qpos") or (0.0, 0.0)
        qpos = tuple(float(v) for v in qpos_raw)[:2]
        if len(qpos) != 2:
            qpos = (0.0, 0.0)
        return State(
            step=int(envelope.get("step", -1)),
            task=str(envelope.get("task_language") or ""),
            eef_pos=pos,
            eef_quat=quat,  # type: ignore[arg-type]
            gripper_qpos=qpos,  # type: ignore[arg-type]
            gripper_opening=abs(qpos[0]) + abs(qpos[1]),
            object_names=tuple(str(n) for n in raw.get("object_names") or ()),
            terminated=bool(envelope.get("terminated")),
            truncated=bool(envelope.get("truncated")),
        )

    def _summary_dict(self) -> dict[str, Any]:
        """Compact state for the per-turn tool feedback (host-facing)."""
        state = self.state()
        return {
            "step": state.step,
            "eef_pos": [round(v, 4) for v in state.eef_pos],
            "eef_yaw": round(state.eef_yaw, 3),
            "eef_pitch": round(state.eef_pitch, 3),
            "gripper_opening": round(state.gripper_opening, 4),
            "terminated": state.terminated,
            "truncated": state.truncated,
        }

    def _summary(self, tool: str, payload: dict[str, Any]) -> dict[str, Any]:
        out = super()._summary(tool, payload)
        if tool == "view_env_state":
            state = payload.get("state") or {}
            out["eef_pos"] = state.get("robot0_eef_pos")
        grip = payload.get("grip")
        if isinstance(grip, dict):
            self._last_grip = grip
            weight = grip.get("weight_n") or 0.0
            impact = (grip.get("support_peak_n") or 0.0) > 1.5 * weight + 0.05
            if grip.get("mode") == "force" or max(grip.get("peak_n") or [0.0]) > 0.0 or impact:
                out["grip"] = {
                    k: grip[k]
                    for k in (
                        "mode", "target_n", "force_n", "peak_n", "held", "slip_mm",
                        "object", "support_n", "support_peak_n", "weight_n",
                        "hand_peak_n", "hand_with", "in_hand_m", "tilt_deg",
                    )
                    if k in grip
                }
        if tool == "place":
            for k in ("contact", "released", "blocked", "blocked_by", "drop_if_released_m", "shift_m"):
                if k in payload:
                    out[k] = payload[k]
        for k in ("watch", "guard"):
            if k in payload:
                out[k] = payload[k]
        steps_mm = (grip or {}).get("step_mm") if isinstance(grip, dict) else None
        if steps_mm:
            # arm travel per control step: speed and standstill (pauses) of the call
            out["motion"] = {
                "moved_mm": round(sum(steps_mm), 1),
                "peak_mm": max(steps_mm),
                "still_steps": sum(v < 0.5 for v in steps_mm),
            }
        return out

    def _check_planar_move(self, target: tuple[float, float, float], current: Sequence[float] | None = None) -> None:
        current = self._current_state().eef_pos if current is None else current
        planar = math.hypot(target[0] - current[0], target[1] - current[1])
        if planar > MAX_PLANAR_MOVE_M + 1e-6:
            raise ValueError(
                f"planar move of {planar:.3f} m exceeds {MAX_PLANAR_MOVE_M} m; "
                "split it into waypoints at carrying height"
            )


ADAPTER = RobotAdapter(
    name="libero",
    robot_cls=LiberoRobot,
    host="pyrualean.hosts.rpent_libero",
    knowledge="libero",
    blurb="a simulated Franka arm in the LIBERO benchmark",
    guides_subdir="robots/libero/guides",
    guide_names=("strict_hybrid_guide.md", "pro_hybrid_guide.md", "env_calibration.md"),
    show_examples="`robo.show('agentview')` or `robo.show('wrist')`",
    services="a frozen Pi0.5 VLA and a SAM3 segmentation service",
    services_novla="a SAM3 segmentation service",
)


__all__ = [
    "ADAPTER",
    "BackProjection",
    "Contact",
    "Gripper",
    "LiberoRobot",
    "MAX_PLANAR_MOVE_M",
    "Move",
    "MovePose",
    "Pick",
    "Place",
    "RESULT_TYPES",
    "RegionCenter",
    "Release",
    "Rotation",
    "STATEFUL_TOOLS",
    "Segment",
    "State",
]
