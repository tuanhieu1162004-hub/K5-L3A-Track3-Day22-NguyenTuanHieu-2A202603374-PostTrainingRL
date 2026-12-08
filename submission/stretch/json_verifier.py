"""S3: strict JSON quantity verifier, independent of the locked C1 protocol.

Contract: one JSON object with exactly one field, net_quantity, whose value
has Python type int (not bool or float). Reject duplicate decoded object keys,
NaN/Infinity, surrounding prose, and truncated output. answer is a canonical
ASCII integer string as in C0. JSON -0 denotes integer zero and is accepted.
"""

import json
import re


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"Non-JSON numeric constant: {value}")


def verify_json_quantity(text, answer, truncated=False) -> float:
    """Return 1.0 only for a complete, unambiguous correct quantity object.

    Invalid types/JSON/schema/answer return 0.0, rather than raising. Duplicate
    key detection happens during parsing, including escaped spellings and
    nested objects. The scalar integer must equal the canonical answer.
    """
    if (not isinstance(text, str) or not isinstance(answer, str)
            or re.fullmatch(r"(?:0|-?[1-9][0-9]*)", answer) is None
            or type(truncated) is not bool or truncated):
        return 0.0
    try:
        parsed = json.loads(text, object_pairs_hook=_unique_object,
                            parse_constant=_reject_constant)
        if (not isinstance(parsed, dict) or set(parsed) != {"net_quantity"}
                or type(parsed["net_quantity"]) is not int):
            return 0.0
        return float(str(parsed["net_quantity"]) == answer)
    except (ValueError, TypeError, RecursionError, OverflowError):
        return 0.0
