"""S4 hand calculations plus mask, normalization and reward-scale invariants."""

import pytest

from rlvr.objectives import aggregate_loss
from submission.stretch.dr_grpo import dr_grpo_loss, fixed_length_loss


def test_full_objective_matches_hand_calculation():
    # Mean-only advantages: [1,0] - 0.5 = [0.5,-0.5]. With epsilon=0.2:
    # token losses are [-0.6] and [0.4,0.5,0.65,49.5]. Last token is masked.
    # L = (-0.6+0.4+0.5+0.65)/(2*4) = 0.95/8 = 0.11875.
    ratios = [[1.4], [0.7, 1.0, 1.3, 99.0]]
    mask = [[1], [1, 1, 1, 0]]
    assert dr_grpo_loss(ratios, [1, 0], mask, G=2, max_len=4) == pytest.approx(0.11875)


def test_three_aggregation_rules_differ_with_identical_token_losses():
    tokens, mask = [[-0.6], [0.4, 0.5, 0.65, 49.5]], [[1], [1, 1, 1, 0]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(-1 / 24)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.2375)
    assert fixed_length_loss(tokens, mask, max_len=4) == pytest.approx(0.11875)


def test_padding_has_no_effect_but_empty_completion_still_counts_in_batch():
    assert fixed_length_loss([[-1], [1, 1, 1]], [[1], [1, 1, 1]], 4) == 0.25
    assert fixed_length_loss([[-1, 999], [1, 1, 1]], [[1, 0], [1, 1, 1]], 4) == 0.25
    assert fixed_length_loss([[-1], []], [[1], []], 4) == -0.125
    assert fixed_length_loss([[999], []], [[0], []], 4) == 0.0
    assert fixed_length_loss([], [], 4) == 0.0


def test_batch_duplication_preserves_mean_loss():
    values, mask = [[-1], [2]], [[1], [1]]
    assert fixed_length_loss(values * 3, mask * 3, 4) == fixed_length_loss(values, mask, 4)


def test_reward_shift_invariance_and_absence_of_std_scaling():
    ratios, mask = [[1.4], [0.7, 1.0, 1.3]], [[1], [1, 1, 1]]
    base = dr_grpo_loss(ratios, [1, 0], mask, 2, max_len=4)
    assert dr_grpo_loss(ratios, [8, 7], mask, 2, max_len=4) == pytest.approx(base)
    assert dr_grpo_loss(ratios, [3, 0], mask, 2, max_len=4) == pytest.approx(3 * base)
    assert dr_grpo_loss(ratios, [1, 1], mask, 2, max_len=4) == 0.0


@pytest.mark.parametrize("max_len", [0, -1, True, 1.5])
def test_invalid_constant_denominator(max_len):
    with pytest.raises(ValueError):
        fixed_length_loss([[1]], [[1]], max_len)


@pytest.mark.parametrize("tokens,mask", [
    ([[1]], []), ([[1, 2]], [[1]]), ([[1]], [[True]]),
    ([[float("nan")]], [[0]]), ([[True]], [[1]]), ([[1]], [[2]]),
    ([[1] * 5], [[1] * 5]),
])
def test_invalid_shapes_losses_and_masks(tokens, mask):
    with pytest.raises(ValueError):
        fixed_length_loss(tokens, mask, max_len=4)


def test_full_objective_rejects_bad_ratio_and_grouping():
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [1, 0], [[1]], G=2)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1]], [1], [[1]], G=2)
    with pytest.raises(ValueError):
        dr_grpo_loss([[-1], [1]], [1, 0], [[0], [1]], G=2)
    with pytest.raises(ValueError):
        dr_grpo_loss([], [], [], G=2, eps_low=-0.2)
