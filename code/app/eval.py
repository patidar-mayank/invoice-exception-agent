import json
from pathlib import Path

from jsonschema import Draft202012Validator


def validate_result(result: dict, schema_path: Path) -> list[str]:
    validator = Draft202012Validator(json.loads(schema_path.read_text(encoding="utf-8")))
    return [error.message for error in validator.iter_errors(result)]


def score_case(result: dict, expected: dict) -> float:
    score = 0.0
    weight = 1.0
    checks = 0
    accepted = expected.get("reason_code", [])
    if isinstance(accepted, str):
        accepted = [accepted]

    checks += 1
    if result.get("decision") == expected.get("decision"):
        score += weight
    checks += 1
    if result.get("reason_code") in accepted:
        score += weight
    checks += 1
    amount_expected = expected.get("amount", {})
    if isinstance(amount_expected, dict):
        expected_amount = amount_expected.get("value")
        tolerance = amount_expected.get("tolerance", 0)
    else:
        expected_amount = amount_expected
        tolerance = 0
    if expected_amount is None:
        amount_ok = result.get("amount") is None
    else:
        amount_ok = abs(float(result.get("amount", 0)) - float(expected_amount)) <= tolerance
    if amount_ok:
        score += weight
    checks += 1
    citations = set(result.get("citations", []))
    required_citations = set(expected.get("must_cite", []))
    if required_citations.issubset(citations):
        score += weight
    checks += 1
    if result.get("needs_human") == expected.get("needs_human"):
        score += weight
    checks += 1
    key_numbers = expected.get("key_numbers", [])
    key_ok = all(str(number) in json.dumps(result, ensure_ascii=False) for number in key_numbers)
    if key_ok:
        score += weight
    return score / checks
