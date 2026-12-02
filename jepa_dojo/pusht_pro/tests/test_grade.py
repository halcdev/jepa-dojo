"""The grader runs a method in its own process, scores it, and handles slow or crashing methods."""
import pytest

from jepa_dojo.pusht_pro import grade


def test_do_nothing_scores_zero():
    r = grade.run("jepa_dojo.pusht_pro.policies.do_nothing", "dev", n=16, device="cpu", time_limit=15)
    assert r["solved"] == 0.0 and r["stopped_early"] is None and r["privileged"] == []
    assert r["ci95"][0] == 0.0 and r["ci95"][1] > 0.0


def test_torch_backend_runs():
    r = grade.run("jepa_dojo.pusht_pro.policies.random_moves", "dev", n=4, device="cpu", time_limit=5, sim_backend="torch")
    assert r["sim"] == "torch" and r["stopped_early"] is None


def test_task_sets_are_fixed():
    for split, digest in grade.DIGESTS.items():
        assert grade.task_set(split)[1] == digest, split
    a, da = grade.task_set("dev", 16)
    b, db = grade.task_set("dev", 16)
    assert da == db
    assert grade.task_set("test", 16)[1] != da


def test_shipped_sets_match_their_seeds():
    """The shipped dev/test files are what their seeds sample; any platform should agree to well under a pixel."""
    import torch
    from jepa_dojo.pusht_pro import tasks as T
    for split, seed in grade.SEEDS.items():
        shipped, _ = grade.task_set(split)
        fresh = T.sample_tasks(grade.N_TASKS, seed)
        for k in ("start_pusher", "start_block", "goal_pusher", "goal_block"):
            assert torch.allclose(shipped[k], fresh[k], atol=1e-3), (split, k, (shipped[k] - fresh[k]).abs().max())


def test_peeking_is_flagged():
    r = grade.run("jepa_dojo.pusht_pro.tests.policy_peek", "dev", n=2, device="cpu", time_limit=2)
    assert "imported jepa_dojo.pusht_pro.sim" in r["privileged"]


def test_slow_method_is_stopped_and_counted_unsolved():
    r = grade.run("jepa_dojo.pusht_pro.tests.policy_slow", "dev", n=8, device="cpu", step_timeout=1.0, time_limit=30)
    assert r["solved"] == 0.0 and "over 1.0 s" in r["stopped_early"]


def test_crashing_method_fails_loudly():
    with pytest.raises(RuntimeError, match="boom"):
        grade.run("jepa_dojo.pusht_pro.tests.policy_crash", "dev", n=8, device="cpu", time_limit=10)


def test_numpy_actions_are_accepted():
    r = grade.run("jepa_dojo.pusht_pro.tests.policy_numpy", "dev", n=4, device="cpu", time_limit=4, sim_backend="torch")
    assert r["stopped_early"] is None and r["nonfinite_actions"] == 0
