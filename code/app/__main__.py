import argparse
import json
import sys
from pathlib import Path

from .config import CODE_DIR, DATA_DIR, load_env_file
from .agents.orchestrator import run_orchestrator
from .eval import score_case, validate_result
from .storage import save_decision_artifacts


load_env_file(CODE_DIR / ".env")


def run_case(case: dict, auto_approve: bool = False) -> dict:
    case_id = case["case_id"]
    invoice_id = case["input"]["invoice_id"]
    result = run_orchestrator(case_id, invoice_id)
    schema_path = DATA_DIR / "schema" / "result.schema.json"
    errors = validate_result(result, schema_path)
    if errors:
        raise RuntimeError("Result failed result.schema.json: " + "; ".join(errors))
    if auto_approve and result["approval_required"]:
        # Part A records pending approval; this compatibility flag cannot approve it.
        result["approval_status"] = "pending"
    save_decision_artifacts(result, invoice_id)
    return result


def cmd_run(args) -> None:
    case = json.loads(Path(args.case).read_text(encoding="utf-8"))
    result = run_case(case, args.auto_approve)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")


def cmd_eval(args) -> None:
    cases_dir = Path(args.cases).resolve()
    expected_dir = cases_dir.parent / "expected"
    if not expected_dir.is_dir():
        expected_dir = cases_dir / "expected"
    per_case = []
    for case_file in sorted(cases_dir.glob("*.json")):
        case = json.loads(case_file.read_text(encoding="utf-8"))
        expected_file = expected_dir / case_file.name
        if not expected_file.is_file():
            print(f"{case['case_id']}: missing expected file", file=sys.stderr)
            per_case.append({"case_id": case["case_id"], "score": 0.0, "specialists": []})
            continue
        expected = json.loads(expected_file.read_text(encoding="utf-8"))
        try:
            result = run_case(case, auto_approve=True)
            score = score_case(result, expected)
            specialists = result.get("invoked_specialists", [])
            out = CODE_DIR / "out" / case_file.name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as error:
            print(f"{case['case_id']}: {type(error).__name__}: {error}", file=sys.stderr)
            score = 0.0
            specialists = []
        per_case.append({
            "case_id": case["case_id"],
            "score": score,
            "specialists": specialists,
        })
        print(f"{case['case_id']}  {score:.2f}  {', '.join(specialists) or 'none'}")
    total = round(100 * sum(row["score"] for row in per_case) / len(per_case), 1) if per_case else 0.0
    print(f"Score: {total}% over {len(per_case)} cases")
    report = {"cases": len(per_case), "score": total, "per_case": per_case}
    if cases_dir.is_relative_to(CODE_DIR / "tests"):
        (CODE_DIR / "tests" / "score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    else:
        (CODE_DIR / "tests" / "baseline_score.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m app", description="UC1: Invoice exception desk")
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run")
    run_parser.add_argument("--case", required=True)
    run_parser.add_argument("--out", required=True)
    run_parser.add_argument("--auto-approve", action="store_true")
    run_parser.set_defaults(func=cmd_run)

    run_case_parser = sub.add_parser("run-case")
    run_case_parser.add_argument("case_file")
    run_case_parser.add_argument("--out", required=True)
    run_case_parser.add_argument("--auto-approve", action="store_true")
    run_case_parser.set_defaults(func=lambda args: cmd_run(
        argparse.Namespace(case=args.case_file, out=args.out, auto_approve=args.auto_approve)
    ))

    eval_parser = sub.add_parser("eval")
    eval_parser.add_argument("--cases", required=True)
    eval_parser.set_defaults(func=cmd_eval)

    eval_cases_parser = sub.add_parser("eval-cases")
    eval_cases_parser.add_argument("cases_folder")
    eval_cases_parser.set_defaults(func=lambda args: cmd_eval(
        argparse.Namespace(cases=args.cases_folder)
    ))

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
