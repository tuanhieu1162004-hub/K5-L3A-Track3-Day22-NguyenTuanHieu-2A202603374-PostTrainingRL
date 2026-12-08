"""S4: beta=0 Dr. GRPO scalar objective with fixed-length normalization.

Mean-center rewards within each group, without dividing by reward std, then
apply PPO clipping and divide masked token loss by B * max_len. This exercise
does not patch the trainer or claim an additional trained checkpoint.
Reference: Understanding R1-Zero-Like Training: A Critical Perspective,
https://arxiv.org/abs/2503.20783 .
"""

import math

from rlvr.objectives import clipped_token_loss, group_advantages


def fixed_length_loss(per_token, mask, max_len=128) -> float:
    """Aggregate masked losses over a constant B * max_len denominator.

    Each row represents one completion and must have at most max_len entries.
    Empty and all-masked rows still count in B. max_len is a positive int,
    masks are ints 0/1, and all losses must be finite real ints/floats; bool
    is rejected. Invalid arguments raise ValueError; an empty batch is 0.0.
    """
    if (type(max_len) is not int or max_len <= 0
            or not isinstance(per_token, list) or not isinstance(mask, list)
            or len(per_token) != len(mask)):
        raise ValueError("Invalid batch shape or max_len")
    total = 0.0
    for losses, flags in zip(per_token, mask):
        if (not isinstance(losses, list) or not isinstance(flags, list)
                or len(losses) != len(flags) or len(losses) > max_len
                or any(type(value) not in (int, float) or not math.isfinite(value)
                       for value in losses)
                or any(type(flag) is not int or flag not in (0, 1) for flag in flags)):
            raise ValueError("Invalid token row or binary mask")
        total += sum(value for value, flag in zip(losses, flags) if flag)
    return float(total / (len(per_token) * max_len)) if per_token else 0.0


def dr_grpo_loss(ratios, rewards, mask, G, max_len=128,
                 eps_low=0.2, eps_high=None) -> float:
    """Compute the mean-only grouped advantage, clipped, masked scalar loss.

    rewards has one scalar per completion; successive G completions form a
    group. ratios and mask have one list per completion. Reject malformed
    shape/domain inputs even if the corresponding tokens would be masked.
    """
    if (not isinstance(ratios, list) or not isinstance(rewards, list)
            or len(ratios) != len(rewards)
            or any(not isinstance(row, list) for row in ratios)):
        raise ValueError("One ratio row is required per completion reward")
    advantages, _ = group_advantages(rewards, G, scale="none")
    # Validate clip bounds even when the batch is empty.
    clipped_token_loss(1.0, 0.0, eps_low, eps_high)
    per_token = [[clipped_token_loss(ratio, advantage, eps_low, eps_high)
                  for ratio in row] for row, advantage in zip(ratios, advantages)]
    return fixed_length_loss(per_token, mask, max_len)
