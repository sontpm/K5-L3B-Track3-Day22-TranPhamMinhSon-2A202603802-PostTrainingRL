"""Tests for Bonus S3 JSON output verifier."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 42}', "42", 1.0),
        ('  {"net_quantity": -7}\n', "-7", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
    ],
)
def test_valid_json_outputs(text, answer, expected):
    assert verify_json_net_quantity(text, answer, truncated=False) == expected
    assert parse_net_quantity_json(text) == int(answer)


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 1, "net_quantity": 42}', "42", False),
        ('{"net_quantity": true}', "1", False),
        ('{"net_quantity": false}', "0", False),
        ('{"net_quantity": 42.0}', "42", False),
        ('{"net_quantity": "42"}', "42", False),
        ('{"net_quantity": null}', "0", False),
        ('{"net_quantity": 41}', "42", False),
        ('{"net_quantity": 42, "extra": 0}', "42", False),
        ('{"answer": 42}', "42", False),
        ('[42]', "42", False),
        ('{"net_quantity": 42', "42", False),
        ('{"net_quantity": 42}', "42", True),
    ],
)
def test_rejects_duplicate_keys_bools_and_invalid_values(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated=truncated) == 0.0
