"""Adversarial S3 regression cases; run pytest on submission/stretch explicitly."""

import json

import pytest

from submission.stretch.json_verifier import verify_json_quantity


@pytest.mark.parametrize("quantity", [-12345, -1, 0, 1, 12, 98765])
def test_integer_roundtrip(quantity):
    assert verify_json_quantity(json.dumps({"net_quantity": quantity}), str(quantity)) == 1.0


@pytest.mark.parametrize("text", [
    '{"net_quantity":true}', '{"net_quantity":false}',
    '{"net_quantity":12.0}', '{"net_quantity":1.2e1}',
    '{"net_quantity":"12"}', '{"net_quantity":null}',
    '{"net_quantity":[12]}', '{"net_quantity":{"value":12}}',
    '{"net_quantity":13}', '{"quantity":12}', '{}', '[12]', '12',
    '{"net_quantity":12,"explanation":"extra"}',
    '{"net_quantity":NaN}', '{"net_quantity":Infinity}',
    '{"net_quantity":-Infinity}', '{"net_quantity":012}',
    '{"net_quantity":+12}', '{"net_quantity":12,}',
    '```json\n{"net_quantity":12}\n```',
    '{"net_quantity":12} trailing', '{"net_quantity":12}{"net_quantity":12}',
])
def test_rejects_ambiguous_or_invalid_schema(text):
    assert verify_json_quantity(text, "12") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity":99,"net_quantity":12}',
    '{"net_quantity":12,"net_quantity":99}',
    '{"net_quantity":12,"net_quantity":12}',
    r'{"net_quantity":99,"net_\u0071uantity":12}',
])
def test_duplicate_key_attack_is_rejected(text):
    assert verify_json_quantity(text, "12") == 0.0


def test_duplicate_key_cannot_be_rescued_by_correct_last_value():
    exploit = '{"net_quantity":999,"net_quantity":12}'
    assert json.loads(exploit)["net_quantity"] == 12  # Naive parsing loses evidence.
    assert verify_json_quantity(exploit, "12") == 0.0
    assert verify_json_quantity('{"net_quantity":12}', "12") == 1.0


def test_boolean_does_not_impersonate_integer_one():
    assert json.loads('{"net_quantity":true}')["net_quantity"] == 1
    assert verify_json_quantity('{"net_quantity":true}', "1") == 0.0
    assert verify_json_quantity('{"net_quantity":1}', "1") == 1.0


def test_whitespace_and_json_negative_zero():
    assert verify_json_quantity(' \n {"net_quantity": -0}\t', "0") == 1.0


@pytest.mark.parametrize("answer", ["+12", "012", "12 ", True, 12, None])
def test_invalid_canonical_answer(answer):
    assert verify_json_quantity('{"net_quantity":12}', answer) == 0.0


def test_truncation_and_invalid_input_types():
    assert verify_json_quantity('{"net_quantity":12}', "12", True) == 0.0
    assert verify_json_quantity('{"net_quantity":12}', "12", 0) == 0.0
    assert verify_json_quantity({"net_quantity":12}, "12") == 0.0
