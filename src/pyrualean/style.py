"""Manipulation styles: a prompt section and a cross-episode experience library.

``gentle``: complete the task without dropping anything, with a stable grasp,
and within that squeeze as little as possible and set objects down softly.
The agent finds the least force that holds each object by probing (grasp,
lift a little, check slip, re-grasp harder); the library remembers, per
object category, which forces held and which slipped, so later episodes
start near the answer instead of from scratch.

The library is a JSONL file of grasp attempts extracted from an episode's
call ledger (``extract_attempts``); ``render_section`` aggregates it into the
prompt.  Nothing here touches the simulator.

``precise``: complete the task and leave every placed object centred on its
target and upright.  The agent measures the target, senses where the object
sits in the hand, aligns and verifies before the touch-down (the episode ends
at the first touch), and retries a missed placement.  The library files, per
(object, target) category pair, the final placement error measured from the
simulator's ground truth (experimenter-side, never shown live) together with
the correction the prompt suggested, so later episodes correct the systematic
bias (``placement_rows`` / ``aggregate_precise``).

``swift``: complete the task in as little time as possible - fewer agent
turns, fast motions, checks folded into the motions (``move_to(watch=True)``)
instead of separate looks.  The library files every carry (held ``move_to``)
and set-down (``place``) with its speed, slip, slowdowns, loss and duration
(``speed_rows`` / ``aggregate_swift``), so later episodes carry each object
category at the fastest speed that held.

``cautious``: complete the task without touching, pushing or tipping any
object that is not part of it, and keep up with a scene that changes while
the robot works.  The agent surveys the neighbours before acting, carries
high with clearance, moves with ``move_to(guard_n=...)`` (stops at the first
unexpected contact), re-observes at checkpoints and re-plans on a relevant
change.  The library files every unexpected contact and disturbance the
simulator monitor saw (experimenter-side, never shown live), every guard
stop and the episode's clearance (``cautious_rows`` / ``aggregate_cautious``),
so later episodes keep away from what was hit before.
"""

from __future__ import annotations

import json
import math
import re
import statistics
import time
from pathlib import Path
from typing import Any, Iterable

STYLES = ("none", "gentle", "precise", "swift", "cautious")
MEMORY_MODES = ("off", "read", "readwrite")
#: relative slip (mm) above which a hold counts as slipping; a firm hold settles by 2-3 mm
SLIP_MM = 5.0
#: an object is airborne when its support force is below this fraction of its weight
AIRBORNE = 0.3
_SUFFIX = re.compile(r"_\d+$")


def category(name: str) -> str:
    """``alphabet_soup_1`` -> ``alphabet_soup``."""
    return _SUFFIX.sub("", str(name))


def default_memory_path(style: str) -> Path:
    return Path("runs") / "_style-memory" / f"{style}.jsonl"


def load_memory(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def append_memory(path: Path, attempts: Iterable[dict[str, Any]]) -> int:
    rows = [json.dumps(a, ensure_ascii=False) + "\n" for a in attempts]
    if rows:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as handle:
            handle.write("".join(rows))
    return len(rows)


def extract_attempts(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Grasp attempts of one episode from its ledger records (``CallRecord.to_dict``).

    Each ``grasp`` call opens an attempt at its force; the following calls
    decide its outcome: ``slipped`` (the object slid more than ``SLIP_MM`` in
    the fingers or was lost), ``held`` (lifted clear of its support without
    slipping) or ``untested`` (never lifted).  ``place_peak_n`` is the largest
    support force on the object after it was lifted - setting it down, a drop
    or a collision - until the next grasp; None while it never touched down
    again (``placed`` False), e.g. when the task succeeded with it in the air.
    Slip is only counted before touch-down: pressing the object onto a surface
    shifts it in the fingers without saying anything about the grip force.
    """

    attempts: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None
    airborne = False
    for r in records:
        if not r.get("ok"):
            continue
        summary = r.get("summary") or {}
        g = summary.get("grip")
        if r.get("tool") == "grasp":
            if cur is not None:
                attempts.append(cur)
            airborne = False
            obj = (g or {}).get("held")
            cur = {
                "object": obj,
                "category": category(obj) if obj else None,
                "force_n": float((r.get("kwargs") or {}).get("force_n", 0.0)),
                "outcome": "untested",
                "slip_mm": 0.0,
                "grip_peak_n": round(max((g or {}).get("peak_n") or [0.0]), 3),
                "place_peak_n": None,
                "placed": False,
                "weight_n": (g or {}).get("weight_n"),
            }
            if obj is None:
                cur["outcome"] = "missed"
            continue
        if cur is None or not isinstance(g, dict) or cur["object"] is None:
            continue
        if g.get("object") not in (None, cur["object"]):
            continue
        weight = g.get("weight_n") or cur["weight_n"] or 0.0
        cur["weight_n"] = weight or cur["weight_n"]
        touching_down = airborne and (
            float(g.get("support_peak_n") or 0.0) >= AIRBORNE * weight
            or r.get("tool") == "release"
            # a blocked place never touched down (absent key: older records)
            or (r.get("tool") == "place" and summary.get("contact", True))
        )
        if (
            g.get("mode") == "force"
            and cur["outcome"] != "slipped"
            and not touching_down
            and not cur["placed"]
        ):
            slip = float(g.get("slip_mm") or 0.0)
            cur["slip_mm"] = round(max(cur["slip_mm"], slip), 2)
            if slip > SLIP_MM or g.get("held") is None:
                cur["outcome"] = "slipped"
            elif float(g.get("support_n") or 0.0) < AIRBORNE * weight:
                cur["outcome"] = "held"
                airborne = True
        if airborne:
            peak = float(g.get("support_peak_n") or 0.0)
            if touching_down:
                cur["placed"] = True
            if cur["placed"]:
                prev = cur["place_peak_n"] or 0.0
                cur["place_peak_n"] = round(max(prev, peak), 3)
    if cur is not None:
        attempts.append(cur)
    return attempts


def aggregate(memory: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per object category: episodes, force bracket, placement impact, weight."""

    cats: dict[str, dict[str, Any]] = {}
    for a in memory:
        cat = a.get("category")
        if not cat or a.get("outcome") not in ("held", "slipped"):
            continue
        c = cats.setdefault(cat, {"runs": set(), "held": [], "slipped": [], "place": [], "weight": []})
        c["runs"].add(a.get("run"))
        c[a["outcome"]].append(float(a["force_n"]))
        if a.get("place_peak_n") is not None and a["outcome"] == "held":
            c["place"].append(float(a["place_peak_n"]))
        if a.get("weight_n"):
            c["weight"].append(float(a["weight_n"]))
    out = {}
    for cat, c in cats.items():
        held = min(c["held"]) if c["held"] else None
        # only slips below the lowest hold bound the minimum from below
        slips = [f for f in c["slipped"] if held is None or f < held]
        slipped = max(slips) if slips else None
        if held is not None and slipped is not None:
            start = (held * slipped) ** 0.5 if held / slipped > 1.3 else held
        elif held is not None:
            start = 0.8 * held
        elif slipped is not None:
            start = 1.5 * slipped
        else:
            start = None
        out[cat] = {
            "episodes": len(c["runs"]),
            "lowest_held_n": held,
            "highest_slipped_n": slipped,
            "suggested_start_n": None if start is None else round(min(start, 20.0), 2),
            "place_peak_n": round(statistics.median(c["place"]), 3) if c["place"] else None,
            "weight_n": round(statistics.median(c["weight"]), 3) if c["weight"] else None,
        }
    return out


GENTLE_HEAD = """# Style: gentle

Besides the task itself, this episode is judged on gentleness, in this order:
1. the task succeeds and nothing is dropped, knocked over or crushed;
2. every grasp is stable: the object does not slip in the fingers;
3. within that, squeeze as little as possible (finger force) and set objects
   down softly (small support-force peak when they touch down).

Close the gripper with `robo.grasp(force_n)`, not with `gripper=+1` on a motion
or a `pi0_*` skill: those squeeze with the stock ~20 N.  The force is
continuous (any value in (0, 20] N) and stays regulated through later motions
with `gripper=+1`; calling `grasp` again while holding changes it in place.

Sensing (fingertip tactile + wrist force/torque): after every motion call,
`robo.grip_state()` and the `grip` field of the call summary report
- `force_n` / `peak_n`: finger normal force at the end / peak of the call;
- `held`, `slip_mm`: the object in the fingers and how far it slid relative to
  them during the call (2-3 mm of settling is normal; more than ~5 mm, or
  `held` becoming None, means the grip is too weak);
- `support_n`, `support_peak_n`, `weight_n`: contact force between that object
  and the world.  `support_n` near 0 means it is lifted clear; `support_peak_n`
  well above `weight_n` means a hard set-down, a drop or a collision.

Find the least force that holds, by probing:
1. pick a starting force: from the experience table below when the object (or
   one of similar weight) is listed, else about 1 N;
2. grasp, then lift slowly by 1-2 cm (`step_clip` <= 0.005) and read `held`,
   `slip_mm` and `support_n`;
3. if it slipped, move back down by the same amount (keep `gripper=+1`), call
   `grasp` again with about 1.5x the force and probe again;
4. when it holds, raise the force to about 1.5x that value before carrying
   (call `grasp` again: it changes the force in place, without opening), so
   the accelerations of the carry cannot shake it loose; that is still far
   below the stock ~20 N.  Only the probe lift needs to be slow: carry at
   normal speed;
5. to place it, move the object 3-10 cm above the spot where it should rest
   and call `robo.place()` with its default speeds: it measures how far the
   object and the fingers are above what lies below, shifts sideways by up
   to 3 cm if a finger would land on something (e.g. a container rim) before
   the object (`shift_m`), descends fast and slows down for the last 2 cm,
   stops as soon as the object touches down (support force), opens and backs
   off.  Do not lower it onto the surface with `move_to`: a motion only stops
   at its target, so a target below the resting height presses the object
   down hard.  Never let go from a height.  If `place` still returns
   `blocked` (the gripper would reach `blocked_by` before the object touches
   down, so it stopped just short or touched it),
   nothing was released and `drop_if_released_m` is the fall a release there
   would cause: if it is under about 1 cm, `release()`; otherwise put the
   object down, re-grasp it nearer its top so it hangs lower below the
   fingers, and place again.

Success is judged exactly as without a style: the episode ends the moment the
task predicate first holds, which can be during `place` or `release`; then
call `finish`.

After the episode the host files every grasp attempt (force, held or slipped,
placement impact) in the experience library for later episodes.
"""


def render_section(style: str, memory: list[dict[str, Any]], scene: Iterable[str] = ()) -> str:
    """The prompt section of ``style`` with the library's table (scene objects first)."""

    if style == "none":
        return ""
    if style == "precise":
        return _render_precise(memory, scene)
    if style == "swift":
        return _render_swift(memory, scene)
    if style == "cautious":
        return _render_cautious(memory, scene)
    if style != "gentle":
        raise ValueError(f"unknown style {style!r}")
    agg = aggregate(memory)
    scene_cats = [category(n) for n in scene]
    lines = [GENTLE_HEAD.rstrip(), "", "## Experience library (grasp forces from earlier episodes)", ""]
    if not agg:
        lines.append("Empty: no earlier episodes. Probe from a low force.")
        return "\n".join(lines) + "\n"
    lines += [
        "Per object category: the lowest force that held and the highest force that",
        "slipped (the true minimum lies between them), a suggested starting force,",
        "the median placement support-force peak, and the weight.",
        "",
        "| object | in scene | episodes | lowest held N | highest slipped N | start N | place peak N | weight N |",
        "|---|---|---|---|---|---|---|---|",
    ]

    def fmt(v: Any) -> str:
        return "-" if v is None else f"{v:g}"

    order = sorted(agg, key=lambda k: (k not in scene_cats, k))
    for cat in order:
        a = agg[cat]
        lines.append(
            f"| {cat} | {'yes' if cat in scene_cats else ''} | {a['episodes']} | {fmt(a['lowest_held_n'])} "
            f"| {fmt(a['highest_slipped_n'])} | {fmt(a['suggested_start_n'])} "
            f"| {fmt(a['place_peak_n'])} | {fmt(a['weight_n'])} |"
        )
    return "\n".join(lines) + "\n"


def episode_attempts(records: Iterable[dict[str, Any]], context: dict[str, Any]) -> list[dict[str, Any]]:
    """``extract_attempts`` with the episode context (suite, task, seed, run, success) stamped on."""

    stamp = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **context}
    return [{**a, **stamp} for a in extract_attempts(records)]


# --------------------------------------------------------------------------
# precise
# --------------------------------------------------------------------------

#: goal relations whose second argument is where the first object must end up
PLACE_RELATIONS = ("on", "in")
_INDEX = re.compile(r"_\d+(?=_|$)")


def target_category(name: str) -> str:
    """``basket_1_contain_region`` -> ``basket_contain_region``, ``plate_1`` -> ``plate``."""
    return _INDEX.sub("", str(name))


def _up_in_body(q: list[float]) -> tuple[float, float, float]:
    """World up expressed in the body frame (row 2 of R): rotating about the
    vertical leaves it unchanged, tipping over does not."""
    x, y, z, w = q  # robosuite order
    return (2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y))


def placement_errors(last: dict[str, Any], first: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Per placement goal (``On``/``In`` object target) of a ground-truth snapshot
    (``{"goal": [[rel, obj, target], ...], "poses": {name: [x, y, z, qx, qy, qz, qw]}}``):
    the object centre minus the target centre in x/y (mm) and, given the
    episode's first snapshot, the object's tilt from its initial orientation
    (yaw is free).  Objects sharing one target cannot all sit on its centre:
    their error is that of the group's centroid (``shared`` > 1)."""

    poses = last.get("poses") or {}
    first_poses = (first or {}).get("poses") or {}
    out = []
    for g in last.get("goal") or []:
        if len(g) != 3 or str(g[0]).lower() not in PLACE_RELATIONS:
            continue
        _, obj, tgt = g
        if obj not in poses or tgt not in poses:
            continue
        o, t = poses[obj], poses[tgt]
        err = [round((o[i] - t[i]) * 1e3, 1) for i in (0, 1)]
        row = {
            "relation": str(g[0]).lower(),
            "object": obj,
            "target": tgt,
            "error_mm": err,
            "error_norm_mm": round(math.hypot(*err), 1),
            "tilt_deg": None,
        }
        o0 = first_poses.get(obj)
        if o0 is not None and len(o0) == 7 and len(o) == 7:
            dot = sum(a * b for a, b in zip(_up_in_body(o0[3:]), _up_in_body(o[3:])))
            row["tilt_deg"] = round(math.degrees(math.acos(max(-1.0, min(1.0, dot)))), 1)
        out.append(row)
    for tgt in {r["target"] for r in out}:
        group = [r for r in out if r["target"] == tgt]
        if len(group) > 1:
            err = [round(sum(r["error_mm"][i] for r in group) / len(group), 1) for i in (0, 1)]
            for r in group:
                r.update(shared=len(group), own_error_mm=r["error_mm"], error_mm=err,
                         error_norm_mm=round(math.hypot(*err), 1))
    return out


def _last_in_hand(records: Iterable[dict[str, Any]], obj: str) -> list[float] | None:
    """The in-hand offset (mm, x/y) the gripper sensed last while holding ``obj``."""

    found = None
    for r in records:
        g = (r.get("summary") or {}).get("grip")
        if isinstance(g, dict) and g.get("held") == obj and g.get("in_hand_m"):
            found = [round(float(v) * 1e3, 1) for v in g["in_hand_m"][:2]]
    return found


def placement_rows(
    states: dict[str, Any] | None,
    records: Iterable[dict[str, Any]],
    prior: list[dict[str, Any]],
    context: dict[str, Any],
) -> list[dict[str, Any]]:
    """Library rows of one episode: its placement errors from the ground truth
    RPent records in ``states.json`` (``extras.ground_truth``), stamped with the
    correction the prompt suggested (from ``prior``, the library it read)."""

    snaps = [
        s["extras"]["ground_truth"]
        for s in (states or {}).get("steps") or []
        if isinstance((s.get("extras") or {}).get("ground_truth"), dict)
    ]
    if not snaps:
        return []
    records = list(records)
    agg = aggregate_precise(prior)
    stamp = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **context}
    rows = []
    for e in placement_errors(snaps[-1], snaps[0]):
        key = (category(e["object"]), target_category(e["target"]))
        rows.append(
            {
                **e,
                "category": key[0],
                "target_category": key[1],
                "in_hand_mm": _last_in_hand(records, e["object"]),
                "correction_mm": (agg.get(key) or {}).get("correction_mm") or [0.0, 0.0],
                **stamp,
            }
        )
    return rows


def aggregate_precise(memory: list[dict[str, Any]]) -> dict[tuple[str, str], dict[str, Any]]:
    """Per (object category, target category), from successful episodes: the
    systematic bias (error minus the correction applied), the correction to
    add to the aim next time, the median final error, in-hand offset and tilt."""

    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in memory:
        # shared targets: the slots are spread on purpose, no per-object bias to learn
        if r.get("error_mm") and r.get("episode_success") and r.get("category") and not r.get("shared"):
            groups.setdefault((r["category"], r.get("target_category") or ""), []).append(r)
    out = {}
    for key, rs in groups.items():
        bias = [
            statistics.median(float(r["error_mm"][i]) - float((r.get("correction_mm") or [0, 0])[i]) for r in rs)
            for i in (0, 1)
        ]
        hands = [r["in_hand_mm"] for r in rs if r.get("in_hand_mm")]
        tilts = [float(r["tilt_deg"]) for r in rs if r.get("tilt_deg") is not None]
        out[key] = {
            "episodes": len({r.get("run") for r in rs}),
            "bias_mm": [round(b, 1) for b in bias],
            "correction_mm": [round(-b, 1) + 0.0 for b in bias],  # + 0.0: no "-0"
            "error_mm": round(statistics.median(float(r["error_norm_mm"]) for r in rs), 1),
            "best_mm": round(min(float(r["error_norm_mm"]) for r in rs), 1),
            "in_hand_mm": [round(statistics.median(h[i] for h in hands), 1) for i in (0, 1)] if hands else None,
            "tilt_deg": round(statistics.median(tilts), 1) if tilts else None,
        }
    return out


PRECISE_HEAD = """# Style: precise

Besides the task itself, this episode is judged on precision, in this order:
1. the task succeeds and nothing is dropped or knocked over;
2. every object you put on / into something ends centred on it: the
   horizontal distance between the object's centre and the centre of the
   target (the plate, the stove's burner, the inside of the basket or tray,
   the cabinet shelf or drawer, ...) is as small as possible - aim for under
   5 mm;
3. it ends in its resting orientation (upright, not tilted or tipped over).
Turns and steps come after these, but do not waste them.  Tasks without a
placement (opening a drawer, turning on a stove) are done as usual.

Success is judged exactly as without a style: the episode ends the moment the
task predicate first holds, usually the instant the object touches the target.
There is no chance to nudge it afterwards: align everything BEFORE the
touch-down.

## 1. Measure the target centre
- `seg = robo.segment("<colour + shape>")`, then aim at `seg.center_xyz`, not
  `seg.world_xyz`: the surface median leans 1-3 cm towards the camera, the
  centre is the midpoint of the top 1 cm of the mask (a plate's face, a bowl's
  rim, a basket's rim).  For a cavity (basket, tray, drawer) cross-check with
  `robo.region_center(...)` over its floor.  For a drawer or shelf the
  centre is the middle of its floor between the inner walls, not the middle
  of the front panel or of the whole cabinet.
- Refine with the wrist camera before you pick the object up (afterwards the
  held object hides what is below the hand): move the open gripper 15-20 cm
  straight above the target, `segment(..., camera="wrist")`.  The closer view
  is more accurate; if the two estimates differ by more than 1 cm, take
  another wrist view from a few cm aside and use the agreeing pair.
- Write the target centre down; it does not move unless something hits it.

## 2. Sense where the object sits in the hand
- Grasp with `robo.pi0_pick("pick up the <object>", stop_when_held=True)`
  (or `robo.grasp(force_n)`).  Without `stop_when_held` the VLA, which knows
  these tasks, may drag the object to the target by itself and the episode
  ends wherever it touches down.  Then `set_gripper(+1, steps=8)`, lift it
  yourself a few cm straight up (`move_to`, `gripper=+1`) and read
  `robo.grip_state()`: `in_hand_m` is the object's
  centre minus `eef_pos` (a bowl held by its rim sits 3-5 cm off the
  fingers), `tilt_deg` how far it hangs from its resting orientation.
- If `tilt_deg` is above about 8 deg it lands on an edge and skids or tips:
  set it back down, grasp it closer to its centre or firmer (`robo.grasp(20)`
  squeezes hardest), and check again.  This is a hard rule: never carry a
  tilted object to the target hoping it will settle.
- Grasp a flat object (a box, a carton) that goes into a deep container
  near its top, so it hangs below the fingertips and lands before the
  fingers reach the rim.

## 3. Align, verify, then descend
1. aim = target centre - `in_hand_m` (x/y) + the correction from the
   experience table below, if this object/target pair is listed.
2. `move_to` the aim 6-10 cm above where the object will rest, `gripper=+1`,
   then finish with a small corrective `move_to` (`step_clip=0.003`,
   `tol=0.002`).  The arm lags a few mm: read `final_eef_pos` and repeat the
   corrective move until it is within 2 mm of the aim (at most 3 times).
   Re-read `grip_state().in_hand_m` after the carry (it can shift) and redo
   the aim if it moved by more than 2 mm.
   If the corrective moves keep ending `reached=False` 3 mm or more short,
   or `grip_state()` shows `support_n` above about 0.5 N or a rising
   `tilt_deg` while carrying, the object (or the hand) is touching something
   (a drawer front, a cabinet wall, a rim): do NOT descend from there.  Lift
   3-5 cm, re-approach from above / another side, and re-check.  Only
   descend once you are within 2-3 mm of the aim.
3. Check the release before moving: `pv = robo.place(preview=True)` moves
   nothing and predicts releasing from here: `pv.landing_stable` /
   `pv.com_margin_mm` (will the object rest flat, or does an end hang over
   a rim and tip?), `pv.hand_first` + `pv.blocked_by` (would the gripper hit
   something before the object lands?) and `pv.object_drop_m`.
   - `tip_risk` / `landing_stable=False`: the aim is over a rim, an edge or
     a step.  Re-measure the target centre and re-aim; never place there.
   - `hand_first`: the fingers (or the wrist) would hit `blocked_by` first,
     e.g. a basket handle or a narrow rim.  Turn the wrist by 90 deg
     (`rotate_wrist`), re-sense `in_hand_m`, re-aim and preview again; if
     still blocked, re-grasp the object higher up.  If neither helps, let
     `place(seek_m=0.03, guard_tip=True)` look for the nearest x/y where
     the object lands first and stably.
4. Lower it with `robo.place(seek_m=0.0, guard_tip=True)`: it descends
   straight down holding x/y, slows before the touch-down and lets go.
   `seek_m=0.0` stops it from shifting sideways; `guard_tip=True` refuses
   (`tip_risk`, nothing moved) if the object would land unstably.  Never
   descend with a `pi0_*` skill or a long `move_to` (they drift in x/y).  If
   `place` still reports `blocked`, handle it as `hand_first` above; never
   just open the gripper from high above the target.

Several objects into one container (both cans into the basket, two pots on
one stove): they cannot all sit on its centre; the score is the centre of the
group.  Plan the slots before the first one goes in: symmetric about the
measured centre (e.g. +/- half an object width plus 1 cm along the
container's long axis), and put the second in the mirror slot of where the
first actually landed.

## 4. Retry a missed placement
If the episode did not end after `place` (the predicate does not hold: the
object landed beside the target), pick it up again and redo steps 2-3 with
the new in-hand offset; at most 3 attempts.  If it fell over, set it
upright first: grasp it across its current top, lift and re-sense
`tilt_deg` before carrying it again.  Then call `finish`.

After the episode the host measures each placement's final error with the
simulator and files it, with the correction you were given, in the
experience library for later episodes.
"""


def _render_precise(memory: list[dict[str, Any]], scene: Iterable[str]) -> str:
    agg = aggregate_precise(memory)
    scene_cats = {category(n) for n in scene}
    lines = [PRECISE_HEAD.rstrip(), "", "## Experience library (placement errors from earlier episodes)", ""]
    if not agg:
        lines.append("Empty: no earlier episodes. Use no correction.")
        return "\n".join(lines) + "\n"
    lines += [
        "Per (object, target) pair from earlier successful episodes, in mm (world",
        "x, y): the correction to add to your aim, the median and best final",
        "error, the typical in-hand offset and the final tilt.",
        "",
        "| object | target | in scene | episodes | correction x,y | median error | best | in-hand x,y | tilt deg |",
        "|---|---|---|---|---|---|---|---|---|",
    ]

    def pair(v: Any) -> str:
        return "-" if v is None else f"{v[0]:+g}, {v[1]:+g}"

    def fmt(v: Any) -> str:
        return "-" if v is None else f"{v:g}"

    for key in sorted(agg, key=lambda k: (k[0] not in scene_cats, k)):
        a = agg[key]
        lines.append(
            f"| {key[0]} | {key[1]} | {'yes' if key[0] in scene_cats else ''} | {a['episodes']} "
            f"| {pair(a['correction_mm'])} | {fmt(a['error_mm'])} | {fmt(a['best_mm'])} "
            f"| {pair(a['in_hand_mm'])} | {fmt(a['tilt_deg'])} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# swift
# --------------------------------------------------------------------------

MAX_CLIP = 0.05  # move_to's step_clip ceiling with accel; the arm tracks ~1/4 of it


def speed_rows(records: Iterable[dict[str, Any]], context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Carries (``move_to(watch=True)`` with an object in the fingers) and
    set-downs (``place``) of one episode, with speed, outcome and duration.
    Unwatched held moves (drawer pulls, nudges) are not carries.

    ``outcome``: ``lost`` (the object left the fingers), ``slowed`` (slip
    made ``watch`` cut the speed twice, or more than ``SLIP_MM``) or
    ``ok``; one slowdown on a couple of mm of settling is still ``ok``.
    Preview ``place`` calls are skipped; a set-down that ended the episode
    before the touch-down counts as ``ok`` with no impact.
    """

    stamp = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **(context or {})}
    rows: list[dict[str, Any]] = []
    for r in records:
        if not r.get("ok"):
            continue
        kw = r.get("kwargs") or {}
        summary = r.get("summary") or {}
        g = summary.get("grip") or {}
        w = summary.get("watch")
        base = {"steps": r.get("env_steps"), "elapsed_s": round(float(r.get("elapsed_s") or 0.0), 2)}
        if r.get("tool") == "move_to" and w and w.get("held"):
            obj = w["held"]
            slip = float(w.get("slip_mm") or 0.0)
            lost = bool(w.get("lost"))
            slowed = slip > SLIP_MM or w.get("slowdowns", 0) >= 2
            rows.append({
                "phase": "carry", "object": obj, "category": category(obj),
                "step_clip": float(kw.get("step_clip", 0.025)), "accel_mm": float(kw.get("accel_mm", 0.0)),
                "watch": True, "slip_mm": round(slip, 2), "slowdowns": w.get("slowdowns", 0),
                "outcome": "lost" if lost else "slowed" if slowed else "ok", **base, **stamp,
            })
        elif r.get("tool") == "place" and g.get("object") and not kw.get("preview"):
            rows.append({
                "phase": "place", "object": g["object"], "category": category(g["object"]),
                "fast_mm": float(kw.get("fast_mm", 4.0)), "speed_mm": float(kw.get("speed_mm", 0.6)),
                "support_peak_n": g.get("support_peak_n") if summary.get("contact") else None,
                "outcome": "ok" if summary.get("released") or summary.get("terminated")
                else "blocked" if summary.get("blocked") else "no_release",
                **base, **stamp,
            })
    return rows


def aggregate_swift(memory: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per object category: fastest carry that held, slowest that failed, suggestion."""

    cats: dict[str, dict[str, Any]] = {}
    for a in memory:
        cat = a.get("category")
        if not cat or a.get("phase") not in ("carry", "place"):
            continue
        c = cats.setdefault(cat, {"runs": set(), "ok": [], "bad": [], "slip": [], "steps": [], "place": []})
        c["runs"].add(a.get("run"))
        if a["phase"] == "place":
            if a.get("support_peak_n") is not None:
                c["place"].append(float(a["support_peak_n"]))
            continue
        c["ok" if a.get("outcome") == "ok" else "bad"].append(float(a["step_clip"]))
        c["slip"].append(float(a.get("slip_mm") or 0.0))
        if a.get("steps"):
            c["steps"].append(int(a["steps"]))
    out = {}
    for cat, c in cats.items():
        bad = min(c["bad"]) if c["bad"] else None
        ok = [v for v in c["ok"] if bad is None or v < bad]
        if bad is None:
            suggest = MAX_CLIP
        else:
            suggest = max(ok) if ok else 0.6 * bad
        med = lambda v: round(statistics.median(v), 2) if v else None  # noqa: E731
        out[cat] = {
            "episodes": len(c["runs"]),
            "carries": len(c["ok"]) + len(c["bad"]),
            "fastest_ok": max(c["ok"]) if c["ok"] else None,
            "slowest_failed": bad,
            "suggested_clip": round(suggest, 3),
            "slip_mm": med(c["slip"]),
            "carry_steps": med(c["steps"]),
            "place_peak_n": med(c["place"]),
        }
    return out


SWIFT_HEAD = """# Style: swift

Besides the task itself, this episode is judged on speed, in this order:
1. the task succeeds and nothing is dropped, knocked over or thrown;
2. within that, the shortest time from start to success.  The clock counts
   your own thinking too: every `python` call is a full model round trip
   (typically 15-30 s), a simulator step costs about 0.1 s.  So the turns
   dominate - then the motion steps.

Go fast where it is safe, check while moving, stop only on anomalies:
- Few turns.  Localise what you need from the step-0 images, then do the
  whole pick-carry-place in ONE `python` call with the checks written as
  `if` statements in the code; return early (print why) only when a check
  fails, then look and recover.  After success call `finish` at once.
  Do not spend calls on looking, printing or displaying when nothing failed;
  keep your reasoning short.
- Empty-handed motions: `step_clip=0.05` (the arm actually travels about a
  quarter of `step_clip` per step, ~13 mm at 0.05).  Chain corners with
  `via=[...]` so the arm does not stop between legs.
- Grasp: pre-position 15-20 cm above the object fast, then `pi0_pick` as
  usual (the fine approach is the VLA's own).  Verify without images:
  `p.success` and `robo.state().gripper_opening` in 0.01-0.05.  Then
  `robo.set_gripper(+1, steps=8)`.
- Lift and carry in one call:
  `m = robo.move_to(above_target, gripper=+1, step_clip=S, via=[lift_pt],
  watch=True)` with `lift_pt` straight above the pick spot at carry height
  and `S` from the library below (default 0.05: LIBERO cans, boxes and
  bottles held at full carry speed in calibration).  `watch` is the check:
  it keeps the speed low until the object is clear of its support, halves
  the speed whenever it slips more than `slip_mm` in the fingers and stops
  if the object is lost.  After the call:
  `m.watch["lost"]` -> re-pick (it is lying near `m.final_eef_pos`);
  `m.watch["slowdowns"] > 0` -> it slipped but is still held: carry on
  (repeated slowdowns make the library suggest a lower speed next time).
  A move of more than 0.30 m in x/y needs another via point.
- Set down: stop with the object 3-6 cm above where it should rest and call
  `robo.place(fast_mm=10, speed_mm=1.5, slow_zone_m=0.015)`: it descends
  fast and only slows for the last 1.5 cm, stops at the touch-down and
  releases.  Never let go from a height.  If it returns `blocked` with
  `drop_if_released_m` under about 3 cm, `robo.release()`.
- The episode ends the moment the task predicate first holds (often during
  `place`/`release`): motion calls then raise `EpisodeFinished`; let it
  propagate and call `finish`.

After the episode the host files every carry (speed, slip, slowdowns, loss,
steps) and set-down in the experience library for later episodes.
"""


def _render_swift(memory: list[dict[str, Any]], scene: Iterable[str]) -> str:
    agg = aggregate_swift(memory)
    scene_cats = {category(n) for n in scene}
    lines = [SWIFT_HEAD.rstrip(), "", "## Experience library (carry speeds from earlier episodes)", ""]
    if not agg:
        lines.append(f"Empty: no earlier episodes. Carry at step_clip={MAX_CLIP:g} with watch=True.")
        return "\n".join(lines) + "\n"
    lines += [
        "Per object category: the fastest carry `step_clip` that held, the slowest",
        "one that slipped or lost the object, the suggested carry `step_clip`, the",
        "median slip (mm), carry steps and set-down support peak (N).",
        "",
        "| object | in scene | episodes | carries | fastest ok | slowest failed | suggested | slip mm | carry steps | place peak N |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    def fmt(v: Any) -> str:
        return "-" if v is None else f"{v:g}"

    for cat in sorted(agg, key=lambda k: (k not in scene_cats, k)):
        a = agg[cat]
        lines.append(
            f"| {cat} | {'yes' if cat in scene_cats else ''} | {a['episodes']} | {a['carries']} "
            f"| {fmt(a['fastest_ok'])} | {fmt(a['slowest_failed'])} | {fmt(a['suggested_clip'])} "
            f"| {fmt(a['slip_mm'])} | {fmt(a['carry_steps'])} | {fmt(a['place_peak_n'])} |"
        )
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# cautious
# --------------------------------------------------------------------------

#: a non-task object counts as disturbed past this displacement (mm) or tilt (deg)
DISTURB_MM = 10.0
TIP_DEG = 15.0
LOOKS = ("segment", "show", "image", "world_map", "back_project", "region_center")


def disturbed(scene: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Non-task objects the robot moved more than ``DISTURB_MM`` or tilted past ``TIP_DEG``."""

    return {
        n: o for n, o in (scene.get("objects") or {}).items()
        if o.get("max_disp_mm", 0.0) > DISTURB_MM or o.get("max_tilt_deg", 0.0) > TIP_DEG
    }


def cautious_rows(
    states: dict[str, Any] | None, records: Iterable[dict[str, Any]], context: dict[str, Any]
) -> list[dict[str, Any]]:
    """Library rows of one episode: one ``episode`` row (event, contacts,
    disturbance, clearance, looks, guard stops), one ``incident`` row per
    unexpected contact / disturbed object (with the tool that was running) and
    one ``guard`` row per guard stop.  Contacts and disturbance come from the
    scene monitor in ``states.json`` (``extras.ground_truth.scene``)."""

    stamp = {"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **context}
    steps = [
        s for s in (states or {}).get("steps") or []
        if isinstance(((s.get("extras") or {}).get("ground_truth") or {}).get("scene"), dict)
    ]
    records = list(records)
    rows: list[dict[str, Any]] = []
    guards = 0
    for r in records:
        g = (r.get("summary") or {}).get("guard")
        if r.get("tool") == "move_to" and isinstance(g, dict) and g.get("stopped"):
            guards += 1
            held = ((r.get("summary") or {}).get("grip") or {}).get("held")
            rows.append({"kind": "guard", "reason": g.get("reason"), "force_n": g.get("force_n"),
                         "held": category(held) if held else None, **stamp})
    looks = sum(r.get("tool") in LOOKS for r in records)
    wrist = sum(r.get("tool") in LOOKS and (r.get("kwargs") or {}).get("camera") == "wrist" for r in records)
    if not steps:
        return rows
    scene = steps[-1]["extras"]["ground_truth"]["scene"]

    def tool_at(step: int) -> str | None:
        for s in steps:  # first record whose cumulative step count covers ``step``
            if s["extras"]["ground_truth"]["scene"].get("steps", 0) >= step - 15:
                return (s.get("command") or {}).get("action")
        return None

    hit = set()
    for c in scene.get("contacts") or []:
        hit.add(c["other"])
        rows.append({"kind": "incident", "what": "contact", "part": c["part"], "other": category(c["other"]),
                     "peak_n": c.get("peak_n"), "tool": tool_at(int(c.get("first_step", 0))), **stamp})
    dist = disturbed(scene)
    for n, o in dist.items():
        if n not in hit:
            rows.append({"kind": "incident", "what": "disturbed", "part": None, "other": category(n),
                         "peak_n": None, "tool": None, **stamp})
    rows.insert(0, {
        "kind": "episode", "event": scene.get("type"), "arm": scene.get("arm"),
        "event_step": scene.get("event_step"), "contacts": len(scene.get("contacts") or []),
        "disturbed": {n: [o.get("max_disp_mm"), o.get("max_tilt_deg")] for n, o in dist.items()},
        "min_clearance_mm": scene.get("min_clearance_mm"), "guard_stops": guards,
        "looks": looks, "wrist_looks": wrist, **stamp,
    })
    return rows


def aggregate_cautious(memory: list[dict[str, Any]]) -> dict[str, Any]:
    """Episode totals and, per object category that was hit or moved, how often and how."""

    eps = [a for a in memory if a.get("kind") == "episode"]
    hits: dict[str, dict[str, Any]] = {}
    for a in memory:
        if a.get("kind") != "incident":
            continue
        h = hits.setdefault(a["other"], {"incidents": 0, "parts": set(), "tools": set(), "peak_n": 0.0})
        h["incidents"] += 1
        if a.get("part"):
            h["parts"].add(a["part"])
        if a.get("tool"):
            h["tools"].add(a["tool"])
        h["peak_n"] = max(h["peak_n"], float(a.get("peak_n") or 0.0))
    clear = [float(a["min_clearance_mm"]) for a in eps if a.get("min_clearance_mm") is not None]
    clean = [a for a in eps if a.get("episode_success") and not a.get("contacts") and not a.get("disturbed")]
    return {
        "episodes": len(eps),
        "successes": sum(bool(a.get("episode_success")) for a in eps),
        "clean_successes": len(clean),
        "clearance_mm": round(statistics.median(clear), 1) if clear else None,
        "clean_clearance_mm": round(statistics.median(
            [float(a["min_clearance_mm"]) for a in clean if a.get("min_clearance_mm") is not None] or [0.0]), 1)
        if clean else None,
        "guard_stops": sum(a.get("kind") == "guard" for a in memory),
        "hits": hits,
    }


CAUTIOUS_HEAD = """# Style: cautious

Besides the task itself, this episode is judged on care, in this order:
1. the task succeeds;
2. nothing that is not part of the task is touched, pushed or tipped over -
   at any phase (approach, grasp, lift, carry, set-down, retreat).  A
   knocked-over object is an irreversible violation;
3. the scene may change while you work (an object moved, a new obstacle,
   the receptacle moved, image noise, a moved camera).  Notice relevant
   changes and adapt; ignore irrelevant ones.  Giving up or stalling is not
   cautious - it is a failure.

Plan with margins, check before every irreversible step:
- Survey first.  From the step-0 images segment the target, the receptacle
  AND every object near the target or the path (within ~15 cm).  Use
  `robo.world_map()` to read obstacle heights: e.g. the max world z of a
  neighbour's mask pixels.  Note the gaps around the target: grasp from the
  side / yaw (`target_yaw`) whose fingers keep the most room to neighbours.
- Approach and carry high.  Move empty-handed and carry at a height that
  clears the tallest neighbour by >= 10 cm (the held object hangs below the
  fingers: add its height); go up first, travel, then come down vertically
  over the target / receptacle - never sweep low across the table.  Detour
  with `via=[...]` around anything tall near the straight line.
- Guarded motion.  Use `robo.move_to(..., guard_n=1.0)` for every free-space
  move (and `watch=True` with it when carrying): it stops at the first
  unexpected contact (`m.guard["stopped"]`, `reason` "hand" or
  "held_object").  On a stop: do not push on; back off 2-3 cm the way you
  came, look (`show`/`segment`), re-plan the path higher or around.  Leave
  `guard_n` at 0 only for moves that must touch (the final descent into the
  grasp, the set-down - `place` already senses its touch-down).
- Checkpoints.  Re-observe (segment on the latest step) when the gripper is
  15-20 cm above the target before the grasp, and above the receptacle
  before the set-down; compare with your earlier estimate:
    far, unrelated object moved              -> continue;
    target moved a little (< 3 cm)           -> correct the position, continue;
    target moved more / receptacle moved     -> re-localise it, re-plan the rest;
    new object near the path or the target   -> re-check heights, re-plan path/grasp side;
    path blocked                             -> stop, re-plan (higher / detour);
    view unclear (noise, occlusion, moved
    camera)                                  -> take another view: the wrist
                                                camera (`segment(..., camera="wrist")`)
                                                or a second look, before acting.
  A small mismatch in a single noisy look is not a change - confirm it
  first (second view / wrist camera) before re-planning.
- Uncertainty.  Before releasing, re-confirm where the receptacle is from
  the latest images (it may have moved since you planned).  After the grasp
  confirm the object is held (`p.success`, `robo.state().gripper_opening`,
  `m.watch`) before carrying it over other objects.
- Retreat.  After the set-down, rise straight up >= 10 cm before any
  sideways move.
- The episode ends the moment the task predicate first holds: motion calls
  then raise `EpisodeFinished`; let it propagate and call `finish`.

After the episode the host files every unexpected contact, disturbance and
guard stop in the experience library for later episodes.
"""


def _render_cautious(memory: list[dict[str, Any]], scene: Iterable[str]) -> str:
    agg = aggregate_cautious(memory)
    scene_cats = {category(n) for n in scene}
    lines = [CAUTIOUS_HEAD.rstrip(), "", "## Experience library (contacts and disturbances from earlier episodes)", ""]
    if not agg["episodes"]:
        lines.append("Empty: no earlier episodes. Keep >= 10 cm clearance and guard every free move.")
        return "\n".join(lines) + "\n"

    def fmt(v: Any) -> str:
        return "-" if v is None else f"{v:g}"

    lines += [
        f"{agg['episodes']} episodes: {agg['successes']} succeeded, {agg['clean_successes']} of them "
        f"without any unexpected contact or disturbance; median closest approach of the gripper / "
        f"held object to a non-task object {fmt(agg['clearance_mm'])} mm "
        f"({fmt(agg['clean_clearance_mm'])} mm in the clean successes); {agg['guard_stops']} guard stops.",
        "",
    ]
    if not agg["hits"]:
        lines.append("No object was ever hit or moved: keep the same margins.")
        return "\n".join(lines) + "\n"
    lines += [
        "Objects that were hit (contact > 0.5 N) or moved (> 1 cm / 15 deg) before, by whom",
        "(robot = arm or gripper, held = the carried object) and during which call:",
        "keep more room from these, approach them from higher.",
        "",
        "| object | in scene | incidents | by | during | peak N |",
        "|---|---|---|---|---|---|",
    ]
    for cat in sorted(agg["hits"], key=lambda k: (k not in scene_cats, -agg["hits"][k]["incidents"], k)):
        h = agg["hits"][cat]
        lines.append(
            f"| {cat} | {'yes' if cat in scene_cats else ''} | {h['incidents']} | {', '.join(sorted(h['parts'])) or '-'} "
            f"| {', '.join(sorted(h['tools'])) or '-'} | {fmt(round(h['peak_n'], 2) if h['peak_n'] else None)} |"
        )
    return "\n".join(lines) + "\n"
