"""Exercise the same grader and policy process at all three stopping thresholds."""
import json
import math
import sys

import pytest
import torch

from jepa_dojo.pusht_pro import grade


class ScriptedPushT:
    """Give three dev tasks known errors while recording the actions applied by the grader."""

    kernel = "scripted"

    def __init__(self, goal):
        self.goal = goal
        self.actions = []

    def step(self, pos, vel, pose, actions):
        self.actions.append(actions.clone())
        t = len(self.actions)
        block = self.goal.clone()
        # The first two blocks settle in stages.
        if t <= 10:
            block[0, 0] += 2
            block[1, 0] += 7
        elif t <= 20:
            block[1, 0] += 3
        # Interrupt the third block's streak on its tenth step. The angle alone
        # breaks the 5-degree hold at step 10 and the 1-degree hold at step 20.
        if t == 10:
            block[2, 2] += math.radians(6)
        elif t == 20:
            block[2, 2] += math.radians(1.25)
        elif t > 20:
            # Shift the origin 1.2 px in local x. Turning the T through 0.75 degrees
            # moves the centre ~0.53 px back, putting it inside 1 px after wrapping.
            a = block[2, 2].item()
            block[2, 0] += 1.2 * math.cos(a)
            block[2, 1] += 1.2 * math.sin(a)
            block[2, 2] += 2 * math.pi + math.radians(0.75)
        return pos, vel, block


@pytest.mark.parametrize("precision, stops", [(None, [10, 10, 10]), (5, [10, 20, 20]), (1, [20, 30, 30])])
def test_precision_stops_only_at_the_selected_hold(monkeypatch, tmp_path, capsys, precision, stops):
    tasks, digest = grade.task_set("dev", 3)
    sim = ScriptedPushT(tasks["goal_block"])
    monkeypatch.setattr(grade, "make_sim", lambda *args: sim)
    path = tmp_path / "scores.jsonl"
    argv = ["grade", "--policy", "jepa_dojo.pusht_pro.tests.policy_numpy", "--tasks", "3",
            "--device", "cpu", "--sim", "torch", "--out", str(path)]
    if precision is None:
        path.write_text('{"previous": true}\n')
    else:
        argv.extend(["--precision", str(precision)])
    monkeypatch.setattr(sys, "argv", argv)
    grade.main()
    record = json.loads(capsys.readouterr().out)
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1] == record
    if precision is None:
        assert rows[:-1] == [{"previous": True}]
        assert "exercise" not in record and "result" not in record
        result = record
    else:
        assert len(rows) == 1 and "solved" not in record
        assert record["exercise"] == "precision" and record["official"] is False
        assert record["position_px"] == record["angle_deg"] == precision
        assert record["hold_steps"] == 10
        result = record["result"]
    assert result["task_set"] == digest and result["privileged"] == []
    assert result["solved"] == 1 and result["steps_to_solve_median"] == sorted(stops)[1]
    # policy_numpy returns +/-0.5 throughout. A zero means the grader masked that action.
    assert len(sim.actions) == max(stops)
    active = torch.stack(sim.actions).ne(0).all(dim=-1)
    assert torch.equal(active, torch.arange(len(active))[:, None] < torch.tensor(stops))


def test_precision_keeps_existing_file_intact(monkeypatch, tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_bytes(b'{"solved": 1.0}\n')
    monkeypatch.setattr(sys, "argv", ["grade", "--policy", "unused", "--precision", "5", "--out", str(path)])
    with pytest.raises(SystemExit) as exc:
        grade.main()
    assert exc.value.code == 2 and path.read_bytes() == b'{"solved": 1.0}\n'


@pytest.mark.parametrize("invalid", [0, 2, 20, True])
def test_rejects_unknown_precision_before_loading_a_policy(invalid):
    with pytest.raises(ValueError, match="precision"):
        grade.run("unused", precision=invalid)


def test_precision_keeps_privileged_warning():
    record = grade.run("jepa_dojo.pusht_pro.tests.policy_peek", n=1, device="cpu", sim_backend="torch",
                       time_limit=1, precision=5)
    assert "imported jepa_dojo.pusht_pro.sim" in record["result"]["privileged"]
    assert record["result"]["solved"] == 0
