"""CPU-only tests of bonus evidence analysis, not synthetic training evidence."""

import pytest

from submission.stretch.gpu_bonus import id_rates, sampling_counts


def test_rates_weight_each_task_before_averaging_and_ignore_greedy():
    rows = [dict(id="task-a", text="receipt 12", answer="12", truncated=False, greedy=False),
            dict(id="task-b", text="receipt 12", answer="12", truncated=False, greedy=False),
            dict(id="task-b", text="wrong 13", answer="12", truncated=False, greedy=False),
            dict(id="task-a", text="wrong 13", answer="12", truncated=False, greedy=True)]
    assert id_rates(rows, "strict") == {"task-a":0.0, "task-b":0.0}
    assert id_rates(rows, "weak") == {"task-a":1.0, "task-b":0.5}


def test_planner_counts_discarded_and_filled_separately():
    event = dict(need=4, rounds=3, round_groups=[4,2,2], groups_generated=8,
                 kept=[1,5], filled=[0,2])
    result = sampling_counts([event] * 30, 90)
    assert result == dict(batches=30, rounds=90, groups_generated=240,
                          groups_used=120, signal_kept=60, zero_std_filled=60,
                          groups_discarded=120)
    baseline = sampling_counts(None, 30)
    assert baseline["groups_generated"] == baseline["groups_used"] == 120
    assert baseline["groups_discarded"] == baseline["zero_std_filled"] == 0


def test_planner_rejects_bad_counts_or_duplicate_membership():
    good = dict(need=4, rounds=1, round_groups=[4], groups_generated=4,
                kept=[0,1,2,3], filled=[])
    with pytest.raises(ValueError):
        sampling_counts([good], 1)
    with pytest.raises(ValueError):
        sampling_counts([good | {"filled":[0]}] * 30, 30)
    with pytest.raises(ValueError):
        sampling_counts([good] * 30, 31)
    with pytest.raises(ValueError):
        sampling_counts(None, 60)
