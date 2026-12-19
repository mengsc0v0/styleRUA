from __future__ import annotations

from pyrualean import style


def rec(tool, grip=None, ok=True, **kwargs):
    summary = {} if grip is None else {"grip": grip}
    return {"tool": tool, "ok": ok, "kwargs": kwargs, "summary": summary}


def g(mode="force", held="soup_1", slip=0.0, support=0.0, peak=0.0, weight=0.25, fpeak=1.0):
    return {
        "mode": mode, "held": held, "slip_mm": slip, "object": "soup_1",
        "support_n": support, "support_peak_n": peak, "weight_n": weight,
        "peak_n": [fpeak, fpeak],
    }


def test_extract_slip_then_hold_then_place():
    records = [
        rec("move_to"),
        rec("grasp", g(support=0.2, fpeak=0.4), force_n=0.3),
        rec("move_to", g(held=None, slip=14.0, support=0.25)),  # probe: left behind
        rec("move_to", g(held="soup_1", slip=1.0, support=0.2)),  # back down
        rec("grasp", g(support=0.2, fpeak=0.6), force_n=0.5),
        rec("move_to", g(slip=2.0, support=0.0)),  # probe: holds
        rec("move_to", g(slip=0.3, support=0.0)),  # carry
        rec("move_to", g(slip=0.4, support=0.24, peak=0.9)),  # set down
        rec("release", g(mode="stock", held=None, support=0.25, peak=0.7)),
    ]
    a = style.extract_attempts(records)
    assert [x["outcome"] for x in a] == ["slipped", "held"]
    assert a[0]["force_n"] == 0.3 and a[0]["place_peak_n"] is None
    assert a[1]["force_n"] == 0.5 and a[1]["place_peak_n"] == 0.9
    assert a[1]["category"] == "soup"


def test_extract_missed_and_untested():
    a = style.extract_attempts([
        rec("grasp", {"mode": "force", "held": None, "peak_n": [0, 0]}, force_n=1.0),
        rec("grasp", g(support=0.25), force_n=2.0),
        rec("move_to", g(support=0.25)),
    ])
    assert [x["outcome"] for x in a] == ["missed", "untested"]


def test_aggregate_brackets_minimum():
    mem = [
        {"category": "soup", "outcome": "slipped", "force_n": 0.2, "run": "a", "weight_n": 0.25},
        {"category": "soup", "outcome": "held", "force_n": 1.0, "run": "a", "place_peak_n": 0.9, "weight_n": 0.25},
        {"category": "soup", "outcome": "held", "force_n": 3.0, "run": "b", "place_peak_n": 0.7},
        {"category": "soup", "outcome": "slipped", "force_n": 5.0, "run": "b"},  # above a hold: ignored
        {"category": "milk", "outcome": "held", "force_n": 2.0, "run": "c"},
    ]
    agg = style.aggregate(mem)
    s = agg["soup"]
    assert s["episodes"] == 2 and s["lowest_held_n"] == 1.0 and s["highest_slipped_n"] == 0.2
    assert abs(s["suggested_start_n"] - (0.2 * 1.0) ** 0.5) < 0.01
    assert s["place_peak_n"] == 0.8
    assert agg["milk"]["suggested_start_n"] == 1.6


def test_render_and_memory_roundtrip(tmp_path):
    path = tmp_path / "m" / "gentle.jsonl"
    assert style.render_section("gentle", style.load_memory(path)).count("Empty") == 1
    attempts = style.episode_attempts(
        [rec("grasp", g(support=0.2), force_n=0.8), rec("move_to", g(support=0.0))],
        {"run": "r1", "suite": "libero_object"},
    )
    assert style.append_memory(path, attempts) == 1
    text = style.render_section("gentle", style.load_memory(path), ["soup_1", "milk_1"])
    assert "| soup | yes | 1 | 0.8 |" in text
    assert style.render_section("none", []) == ""


def test_gentle_uses_the_baseline_success_rule():
    assert "first holds" in style.GENTLE_HEAD
    assert "Success is judged on" not in style.GENTLE_HEAD
    assert not hasattr(style, "SUCCESS_AT_FINISH")


def _rec(tool, grip, **kwargs):
    return {"tool": tool, "ok": True, "kwargs": kwargs, "summary": {"grip": grip}}


def _g(mode="force", held="salad_dressing_1", slip=0.0, support=0.0, peak=0.0):
    return {
        "mode": mode, "target_n": 0.8, "peak_n": [0.8, 0.8], "held": held,
        "slip_mm": slip, "object": "salad_dressing_1", "support_n": support,
        "support_peak_n": peak, "weight_n": 0.2137,
    }


def test_press_on_touchdown_is_not_counted_as_slip():
    records = [
        _rec("grasp", _g(support=0.24, peak=0.3), force_n=0.8),
        _rec("move_to", _g(slip=0.2)),  # lift clear
        _rec("move_to", _g(slip=4.81, support=1.49, peak=14.09)),  # pressed into the basket
        _rec("release", _g(mode="stock", held=None, support=0.21, peak=0.36)),
    ]
    [a] = style.extract_attempts(records)
    assert a["outcome"] == "held" and a["slip_mm"] == 0.2
    assert a["placed"] and a["place_peak_n"] == 14.09


def test_place_call_is_the_placement():
    records = [
        _rec("grasp", _g(support=0.24, peak=0.3), force_n=0.8),
        _rec("move_to", _g(slip=0.3)),
        _rec("place", _g(mode="stock", held=None, slip=0.0, support=0.21, peak=0.4)),
    ]
    [a] = style.extract_attempts(records)
    assert a["outcome"] == "held" and a["placed"] and a["place_peak_n"] == 0.4


def test_blocked_place_is_not_a_placement():
    blocked = _rec("place", _g(slip=0.4))
    blocked["summary"].update(contact=False, blocked=True, blocked_by="basket_1")
    records = [
        _rec("grasp", _g(support=0.24, peak=0.3), force_n=0.8),
        _rec("move_to", _g(slip=0.3)),
        blocked,
        _rec("release", _g(mode="stock", held=None, slip=0.0, support=0.21, peak=0.9)),
    ]
    [a] = style.extract_attempts(records)
    assert a["outcome"] == "held" and a["slip_mm"] == 0.4
    assert a["placed"] and a["place_peak_n"] == 0.9


def test_gentle_prompt_explains_blocked_place():
    assert "blocked_by" in style.GENTLE_HEAD and "re-grasp" in style.GENTLE_HEAD


def test_gentle_prompt_carries_with_margin_and_trusts_place():
    head = style.GENTLE_HEAD
    assert "1.5x" in head and "without opening" in head
    assert "drop_if_released_m" in head and "shift_m" in head
    assert "default speeds" in head


def gt(bowl_xy, quat=(0.0, 0.0, 0.0, 1.0)):
    return {
        "goal": [["On", "bowl_1", "plate_1"], ["Open", "drawer_1"]],
        "poses": {"bowl_1": [*bowl_xy, 0.9, *quat], "plate_1": [0.1, 0.2, 0.9, 0, 0, 0, 1]},
    }


def test_placement_errors_from_ground_truth():
    s = 2 ** -0.5  # 90 deg about x: tipped over
    (e,) = style.placement_errors(gt((0.103, 0.196), (s, 0, 0, s)), gt((0.0, 0.0)))
    assert e["error_mm"] == [3.0, -4.0] and e["error_norm_mm"] == 5.0
    assert e["tilt_deg"] == 90.0
    assert style.target_category("basket_1_contain_region") == "basket_contain_region"


def test_placement_tilt_ignores_yaw_and_shared_targets_score_the_centroid():
    s = 2 ** -0.5
    lying = (s, 0, 0, s)  # a can modelled lying down, at rest
    yawed = (0.5, 0.5, 0.5, 0.5)  # the same, turned 90 deg about world z
    (e,) = style.placement_errors(gt((0.1, 0.2), yawed), gt((0.0, 0.0), lying))
    assert e["tilt_deg"] == 0.0
    two = {
        "goal": [["In", "a_1", "basket_1_contain_region"], ["In", "b_1", "basket_1_contain_region"]],
        "poses": {"a_1": [0.13, 0.2, 0.9], "b_1": [0.07, 0.21, 0.9], "basket_1_contain_region": [0.1, 0.2, 0.9]},
    }
    rows = style.placement_errors(two)
    assert [r["error_mm"] for r in rows] == [[0.0, 5.0], [0.0, 5.0]] and rows[0]["shared"] == 2
    assert rows[0]["own_error_mm"] == [30.0, 0.0]
    assert style.aggregate_precise([{**r, "category": "a", "episode_success": True} for r in rows]) == {}


def test_precise_library_learns_the_bias_through_corrections():
    hold = rec("move_to", {"held": "bowl_1", "in_hand_m": [0.0, -0.04, -0.01]})
    ctx = {"run": "r1", "episode_success": True}
    first = style.placement_rows({"steps": [{"extras": {"ground_truth": gt((0.11, 0.2))}}]}, [hold], [], ctx)
    assert first[0]["correction_mm"] == [0.0, 0.0] and first[0]["in_hand_mm"] == [0.0, -40.0]
    agg = style.aggregate_precise(first)[("bowl", "plate")]
    assert agg["correction_mm"] == [-10.0, 0.0]
    # the next episode applied -10 mm and still landed 2 mm long: the bias is 12 mm
    second = style.placement_rows(
        {"steps": [{"extras": {"ground_truth": gt((0.102, 0.2))}}]}, [], first, {**ctx, "run": "r2"}
    )
    assert second[0]["correction_mm"] == [-10.0, 0.0]
    agg = style.aggregate_precise(first + second)[("bowl", "plate")]
    assert agg["correction_mm"] == [-11.0, 0.0] and agg["episodes"] == 2
    text = style.render_section("precise", first + second, ["bowl_1", "plate_1"])
    assert "| bowl | plate | yes | 2 | -11, +0 |" in text
    assert "center_xyz" in text and "in_hand_m" in text and "seek_m=0.0" in text
    assert "place(preview=True)" in text and "guard_tip=True" in text
    assert style.placement_rows(None, [], [], ctx) == []


def mv(step_clip, watch=None, grip=None, steps=20, **kw):
    r = rec("move_to", grip, step_clip=step_clip, gripper=1.0, **kw)
    if watch is not None:
        r["summary"]["watch"] = watch
    r["env_steps"] = steps
    return r


def w(lost=False, slowdowns=0, slip=0.2, held="soup_1"):
    return {"held": held, "lifted_at_step": 1, "slip_mm": slip, "slowdowns": slowdowns, "lost": lost}


def test_swift_rows_classify_carries_and_set_downs():
    place = rec("place", g(mode="stock", peak=3.0), fast_mm=10.0)
    place["summary"].update(released=True, contact=True)
    records = [
        rec("move_to", None, step_clip=0.05),  # empty-handed: not a carry
        mv(0.05, w()),
        mv(0.05, w(slowdowns=1, slip=2.5)),  # settling: still ok
        mv(0.05, w(slowdowns=2, slip=4.5)),
        mv(0.03, w(lost=True)),
        mv(0.02, None, g(mode="stock", slip=60.0)),  # unwatched (a drawer pull): not a carry
        place,
        rec("place", g(mode="stock"), preview=True),  # a look, not a set-down
    ]
    rows = style.speed_rows(records, {"run": "r1"})
    assert [r["outcome"] for r in rows] == ["ok", "ok", "slowed", "lost", "ok"]
    assert [r["phase"] for r in rows] == ["carry"] * 4 + ["place"]
    assert rows[0]["category"] == "soup" and rows[0]["run"] == "r1" and rows[0]["steps"] == 20
    assert rows[-1]["support_peak_n"] == 3.0 and rows[-1]["fast_mm"] == 10.0


def test_swift_library_suggests_fastest_safe_speed():
    def row(clip, outcome, run="a"):
        return {"phase": "carry", "category": "milk", "step_clip": clip, "outcome": outcome, "run": run}

    assert style.aggregate_swift([row(0.03, "ok")])["milk"]["suggested_clip"] == style.MAX_CLIP
    agg = style.aggregate_swift([row(0.03, "ok"), row(0.04, "ok", "b"), row(0.05, "slowed", "b")])
    assert agg["milk"]["suggested_clip"] == 0.04 and agg["milk"]["episodes"] == 2
    assert agg["milk"]["slowest_failed"] == 0.05 and agg["milk"]["carries"] == 3
    assert style.aggregate_swift([row(0.05, "lost")])["milk"]["suggested_clip"] == 0.03


def test_swift_render_and_memory_roundtrip(tmp_path):
    text = style.render_section("swift", [], ["milk_1"])
    assert "Style: swift" in text and "watch=True" in text and "Empty" in text
    path = tmp_path / "swift.jsonl"
    style.append_memory(path, style.speed_rows([mv(0.05, w(held="milk_1"))], {"run": "x"}))
    text = style.render_section("swift", style.load_memory(path), ["milk_1"])
    assert "| milk | yes | 1 | 1 | 0.05 | - | 0.05 |" in text


def _scene_states(contacts, objects, steps=(10, 40)):
    gt = lambda n: {"scene": {"arm": "dynamic", "type": "obstacle_insertion", "event_step": 30,  # noqa: E731
                              "contacts": contacts, "objects": objects, "min_clearance_mm": 12.0, "steps": n}}
    return {"steps": [
        {"command": {"action": "move_to"}, "extras": {"ground_truth": gt(steps[0])}},
        {"command": {"action": "pi0_pick"}, "extras": {"ground_truth": gt(steps[1])}},
    ]}


def test_cautious_rows_attribute_contacts_and_guard_stops():
    states = _scene_states(
        [{"part": "robot", "other": "ketchup_1", "first_step": 40, "samples": 3, "peak_n": 2.1}],
        {"ketchup_1": {"max_disp_mm": 25.0, "max_tilt_deg": 3.0}, "milk_1": {"max_disp_mm": 0.4, "max_tilt_deg": 20.0},
         "butter_1": {"max_disp_mm": 0.2, "max_tilt_deg": 0.1}},
    )
    records = [
        {"tool": "segment", "kwargs": {"camera": "wrist"}, "ok": True},
        {"tool": "move_to", "ok": True, "summary": {"guard": {"stopped": True, "reason": "hand", "force_n": 1.3}}},
        {"tool": "move_to", "ok": True, "summary": {"guard": {"stopped": False}}},
    ]
    rows = style.cautious_rows(states, records, {"run": "r", "episode_success": True})
    ep = rows[0]
    assert ep["kind"] == "episode" and ep["contacts"] == 1 and ep["guard_stops"] == 1
    assert ep["looks"] == 1 and ep["wrist_looks"] == 1 and set(ep["disturbed"]) == {"ketchup_1", "milk_1"}
    inc = [r for r in rows if r["kind"] == "incident"]
    assert {(r["what"], r["other"], r["tool"]) for r in inc} == {("contact", "ketchup", "pi0_pick"), ("disturbed", "milk", None)}
    assert [r["reason"] for r in rows if r["kind"] == "guard"] == ["hand"]
    assert [r["kind"] for r in style.cautious_rows(None, records, {})] == ["guard"]  # no monitor: guard rows only


def test_cautious_library_render(tmp_path):
    text = style.render_section("cautious", [], ["ketchup_1"])
    assert "Style: cautious" in text and "guard_n" in text and "Empty" in text
    states = _scene_states([{"part": "held", "other": "ketchup_1", "first_step": 20, "peak_n": 1.5}],
                           {"ketchup_1": {"max_disp_mm": 3.0, "max_tilt_deg": 1.0}})
    path = tmp_path / "cautious.jsonl"
    style.append_memory(path, style.cautious_rows(states, [], {"run": "a", "episode_success": True}))
    agg = style.aggregate_cautious(style.load_memory(path))
    assert agg["episodes"] == 1 and agg["clean_successes"] == 0 and agg["hits"]["ketchup"]["incidents"] == 1
    text = style.render_section("cautious", style.load_memory(path), ["ketchup_1"])
    assert "| ketchup | yes | 1 | held | move_to | 1.5 |" in text
