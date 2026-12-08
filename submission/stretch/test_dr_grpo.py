"""Hand-calculated tests for Bonus S4 Dr. GRPO objective variant."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_aggregate_loss


def test_dr_grpo_advantages_vs_grpo():
    # Binary [1, 0, 0, 1]: GRPO divides by std + eps (~0.5774), Dr. GRPO centers only.
    grpo_adv, _ = group_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    dr_adv = dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], G=4)
    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5])
    assert grpo_adv[0] > dr_adv[0]

    # Small reward differences [0.1, 0.0, 0.0, 0.1]: GRPO amplifies to +/-0.865,
    # whereas Dr. GRPO keeps advantage proportional to the actual reward gap (+/-0.05).
    grpo_small, _ = group_advantages([0.1, 0.0, 0.0, 0.1], G=4)
    dr_small = dr_grpo_advantages([0.1, 0.0, 0.0, 0.1], G=4)
    assert dr_small == pytest.approx([0.05, -0.05, -0.05, 0.05])
    assert grpo_small[0] == pytest.approx(0.86455, abs=1e-4)


def test_dr_grpo_aggregate_loss_hand_calculated():
    tokens = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    # Dr. GRPO divides total masked loss (-1 + 3 = 2) by batch_size * max_len (2 * 4 = 8) = 0.25.
    assert dr_grpo_aggregate_loss(tokens, mask, max_len=4) == pytest.approx(0.25)


def test_dr_grpo_edge_cases():
    assert dr_grpo_advantages([], G=4) == []
    assert dr_grpo_aggregate_loss([], [], max_len=4) == 0.0
    assert dr_grpo_aggregate_loss([[3.0]], [[0]], max_len=4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_aggregate_loss([[1.0]], [[1]], max_len=0)
