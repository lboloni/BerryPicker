"""Learning from experience, without a model (PLAN-LearningFromExperience.md, "Tests")"""
import json

import numpy as np
import pytest
from PIL import Image

from _experimental._2026_12_17_explained_proprioception import experience as ex
from _experimental._2026_12_17_explained_proprioception import experience_vlm as vlm

FIELDS = ["height", "gripper"]
ROBOT = {"POS_MIN": {"height": 0.0, "gripper": 0.0}, "POS_MAX": {"height": 10.0, "gripper": 100.0},
         "UNITS": {"height": "inch", "gripper": "percent"}}
MASK = np.zeros((100, 100), dtype=bool)
MASK[40:60, 40:60] = True       # the robot is at 400-600 of 1000

ANSWER = """1. PARTS
- elbow: visible (300, 200)
- **wrist**: partly visible, (500, 510)
gripper: visible | (900, 900), open
- left finger: not visible

2. FIELDS
height: needs elbow and wrist; evidence: the wrist is low; readable: yes
gripper: needs gripper; evidence: the gap is wide; readable: yes
corrections used: C1.2, C3.1

3. ANSWER
{"height": 4, "gripper": 80, "confidence": {"height": 0.5, "gripper": 0.5}}"""


def png(size=100):
    return ex.to_png(Image.new("RGB", (size, size), (90, 120, 150)))


def test_reward():
    assert ex.rewards([0.5, 0.9, 0.2], [0.5, 0.5, 0.5], [0.3, 0.5, 0.2], [False, False, True]) == pytest.approx([0.2, -0.4, 0.0])


def test_parse_parts_and_fields():
    parts = ex.parse_parts(ANSWER)
    assert parts["wrist"] == {"seen": "partly visible", "at": [[500, 510]]}
    assert parts["left finger"] == {"seen": "not visible", "at": []}
    assert set(parts) == {"elbow", "wrist", "gripper", "left finger"}
    assert ex.parse_field_lines(ANSWER, FIELDS)["height"] == {"needs": "elbow and wrist", "evidence": "the wrist is low"}
    assert ex.corrections_used(ANSWER) == ["C1.2", "C3.1"]


def test_parse_copied_placeholders():
    text = ("<part>: wrist: visible; at (710, 500); recognized by the block near (1, 2)\n\n"
            "<field>: height: needs wrist and shadow; readable: yes; evidence: a gap; compared with the examples: lower")
    assert ex.parse_parts(text) == {"wrist": {"seen": "visible", "at": [[710, 500]]}}
    assert ex.parse_field_lines(text, FIELDS)["height"] == {"needs": "wrist and shadow", "evidence": "a gap"}


def test_invented_hand_marks_do_not_count():
    parts = ex.parse_parts(ANSWER)
    assert ex.supported("elbow and wrist", parts, MASK, 60)
    assert not ex.supported("gripper", parts, MASK, 60)             # the mark is off the robot
    assert not ex.supported("both fingers", parts, MASK, 60)        # no mark at all
    assert ex.supported("shoulder", parts, MASK, 60)                # not a part of the hand


def test_record(monkeypatch):
    values, sigmas = {"height": 4.0, "gripper": 80.0}, {"height": 1.0, "gripper": 1.0}
    monkeypatch.setattr(ex, "parse_answer", lambda *a, **k: (values, sigmas))
    monkeypatch.setattr(ex, "spans", lambda robot: [10.0, 100.0])
    monkeypatch.setattr(ex, "normalized_answer", lambda *a: ([0.4, 0.8], [0.1, 0.1], [False, False]))
    record = ex.make_record(ROBOT, FIELDS, [ANSWER], [0.4, 0.8], ([0.1, 0.1], [0.2, 0.2]), MASK, 60)
    assert record["fields"]["height"]["counted"] == pytest.approx(0.3)
    assert record["fields"]["gripper"]["reward"] == pytest.approx(0.7)
    assert record["fields"]["gripper"]["counted"] == 0.0
    json.dumps(record)


def test_split_is_disjoint():
    demo = np.repeat([0, 1, 2, 3], 50)
    learn, gate = ex.split_rows(demo, 2, [3, 110], seed=0, rounds=3, learn_frames=20, gate_frames=30)
    flat = [row for rows in learn for row in rows]
    assert len(flat) == len(set(flat)) == 60 and len(gate) == 30
    assert not set(flat) & set(gate) and not {3, 110} & (set(flat) | set(gate))
    assert all(demo[row] == 2 for row in gate) and all(demo[row] != 2 for row in flat)


def test_settled():
    targets = np.array([[0.1], [0.1], [0.5], [0.5]])
    assert ex.settled(targets, np.array([0, 0, 0, 1]))[:, 0].tolist() == [False, True, False, False]


def test_choose_cases():
    def record(frame, reward, value, error=0.1):
        return {"frame": frame, "fields": {"height": {"reward": reward, "value": value, "fallback_error": error}}}
    records = [record(0, -0.5, 1), record(1, -0.1, 1), record(2, 0.2, 1), record(3, 0, None, 0.1), record(4, 0, None, 0.4),
               record(5, -0.2, 1)]
    is_settled = np.ones((6, 1), dtype=bool)
    cases = ex.choose_cases(records, is_settled, ["height"], np.random.default_rng(0), 1, 1, 1)
    assert cases[0] == (0, "height") and cases[1][0] in (1, 5) and cases[2] == (4, "height")
    is_settled[0] = False       # a moving field comes after the settled ones
    assert ex.choose_cases(records, is_settled, ["height"], np.random.default_rng(0), 1, 0, 0) == [(5, "height")]


def test_comparison_row():
    targets = np.array([[0.1, 0.9], [0.8, 0.9], [0.8, 0.2], [0.8, 0.2]])
    assert ex.comparison_row(targets, [0, 1, 2], 0, 0.8, like=[0.1, 0.25]) == 2


def test_changes():
    now = [{"id": "C1.1", "field": "height", "text": "old"}]
    proposed = [{"action": "change", "field": "height", "id": "C1.1", "text": "new"},
                {"action": "add", "field": "gripper", "text": "look at the gap"},
                {"action": "add", "field": "gripper", "text": "a second one"},
                {"action": "delete", "field": "gripper", "id": "C1.1"},
                {"action": "add", "field": "nose", "text": "x"}]
    valid, dropped = ex.check_changes(proposed, now, FIELDS, 2, 20)
    assert [c["id"] for c in valid] == ["C1.1", "C2.2"] and len(dropped) == 3
    after = ex.apply_changes(now, valid)
    assert [c["text"] for c in after] == ["new", "look at the gap"] and now[0]["text"] == "old"
    assert ex.apply_changes(after, [{"action": "delete", "field": "height", "id": "C1.1"}]) == after[1:]
    assert ex.check_changes(proposed[1:2], now, FIELDS, 2, 1)[0] == []       # the list is full
    assert ex.check_changes([{"action": "change", "field": "height", "id": "C9.9", "text": "x"}], now, FIELDS, 2, 20)[0] == []


def test_gate():
    noise = np.random.default_rng(0).normal(0, 0.05, 60)
    before = np.zeros(60)
    assert ex.gate(before, 0.1 + noise)["kept"]
    assert not ex.gate(before, -0.1 + noise)["kept"]
    assert not ex.gate(before, before)["kept"]


def test_recalibration():
    def record(x, value=1.0):
        return {"fields": {"height": {"value": value, "prediction": x, "truth_normalized": 0.5 * x + 0.1}}}
    records = [record(x) for x in np.linspace(0, 1, 12)]
    line = ex.recalibration(records + [record(5.0, None)], ["height"])["height"]
    assert (line["slope"], line["intercept"], line["frames"]) == (pytest.approx(0.5), pytest.approx(0.1), 12)
    assert ex.recalibration(records[:5], ["height"])["height"]["slope"] == 1.0


def test_pictures_outside_the_image():
    ex.draw_marks(png(), [("gripper", [1400, -50]), ("wrist", [0, 1000])])
    for at in ([0, 0], [1000, 1000], [1400, -50]):
        assert ex.to_image(ex.cut_out(png(), at, 160, 256)).size == (256, 256)
    assert not ex.on_robot(MASK, [1400, 500]) and ex.on_robot(MASK, [500, 500])


class FakeBackend:
    """Answers from a list, and keeps what it was asked"""
    def __init__(self, answers):
        self.answers, self.asked = list(answers), []

    def chat(self, system, turns):
        self.asked.append((system, turns))
        return self.answers.pop(0)


def texts(turns):
    return "\n".join(content for _, parts in turns for kind, content in parts if kind == "text")


def test_visual_check(monkeypatch):
    monkeypatch.setattr(vlm, "user_parts", lambda context, png, final=None: [("text", final), ("image", png)])
    first = "PARTS\nelbow: visible (10, 10)\nwrist: visible (500, 500)\ngripper: visible (900, 900)\nleft finger: visible (550, 550)"
    backend = FakeBackend([first, '{"1": "wrist or white disc", "2": "bare table"}', ANSWER])
    answers, rejected = vlm.read_frame(backend, {"system": "S", "fields": FIELDS}, png(), MASK)
    # the gripper by the mask, the finger by the blind check; the elbow is not checked
    assert [name for name, _ in rejected] == ["gripper", "left finger"] and answers == [first, ANSWER]
    blind_system, blind_turns = backend.asked[1]
    assert "finger" not in texts(blind_turns) and "left finger" not in blind_system and len(blind_turns) == 1
    assert "- gripper at (900, 900)" in texts(backend.asked[2][1])


def test_visual_check_of_an_empty_mask(monkeypatch):
    monkeypatch.setattr(vlm, "user_parts", lambda context, png, final=None: [("text", final)])
    backend = FakeBackend(["PARTS\nwrist: visible (500, 500)", ANSWER])
    _, rejected = vlm.read_frame(backend, {"system": "S", "fields": FIELDS}, png(), np.zeros((100, 100), dtype=bool))
    assert rejected == [("wrist", [500, 500])] or rejected == [["wrist", [500, 500]]]


def test_prompts_are_filled_in():
    context = {"system": "S", "fields": FIELDS}
    backend = FakeBackend(["no JSON", '{"changes": []}'])
    diagnosis = {"field": "height", "answered": 1.0, "truth": 2.0, "cause": "wrong part", "noticed": "n", "lesson": "l"}
    assert vlm.propose(backend, context, [diagnosis], "PATTERN", [{"id": "C1.1", "field": "height", "text": "t"}], 20) == []
    assert len(backend.asked) == 2          # asked once more
    text = texts(backend.asked[0][1])
    assert "PATTERN" in text and "C1.1 (height). t" in text and "{errors}" not in text and '"action": "add"' in text
    record = {"texts": ["an answer"], "parts": {"wrist": {"seen": "visible", "at": [[500, 500]]}},
              "fields": {"height": {"value": None, "truth": 2.0}}}
    backend = FakeBackend(['{"cause": "cue misread", "noticed": "n", "lesson": "l"}'])
    assert vlm.post_mortem(backend, context, record, "height", "inch", png(), [(2.0, png())])["cause"] == "cue misread"
    text = texts(backend.asked[0][1])
    assert "The true value is: 2.0 inch" in text and "{causes}" not in text


def test_corrections_in_the_prompt():
    from _experimental._2026_12_08_vlm_proprioception.vlm_context import corrections_text
    text = corrections_text([{"id": "C1.2", "field": "gripper", "text": "Look at the gap."}])
    assert "C1.2" in text and "Look at the gap." in text and "corrections used:" in text
