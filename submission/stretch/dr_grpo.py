"""Bonus S4: Dr. GRPO objective variant (unscaled advantages and constant length norm)."""

import math


def _is_finite_number(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Compute Dr. GRPO group-centered advantages without dividing by group std."""
    if not isinstance(rewards, list) or not all(_is_finite_number(r) for r in rewards):
        raise ValueError("rewards phải là list các số hữu hạn.")
    if type(G) is not int or G < 1:
        raise ValueError("G phải là int dương.")
    if len(rewards) % G != 0:
        raise ValueError("Độ dài rewards phải là bội của G.")
    if not rewards:
        return []

    advantages: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start : start + G]]
        mean_g = sum(group) / G
        advantages.extend(r - mean_g for r in group)
    return advantages


def dr_grpo_aggregate_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Aggregate masked token losses normalized by constant `batch_size * max_len`."""
    if type(max_len) is not int or max_len < 1:
        raise ValueError("max_len phải là int dương.")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là hai list cùng độ dài.")

    total_loss = 0.0
    for pt_row, mk_row in zip(per_token, mask):
        if not isinstance(pt_row, list) or not isinstance(mk_row, list) or len(pt_row) != len(mk_row):
            raise ValueError("Mỗi hàng của per_token và mask phải cùng độ dài.")
        for val, m in zip(pt_row, mk_row):
            if not _is_finite_number(val):
                raise ValueError("Token loss phải là số hữu hạn.")
            if type(m) is not int or m not in (0, 1):
                raise ValueError("Mask phải là int 0 hoặc 1.")
            if m == 1:
                total_loss += float(val)

    if not per_token:
        return 0.0
    return float(total_loss / (len(per_token) * max_len))
