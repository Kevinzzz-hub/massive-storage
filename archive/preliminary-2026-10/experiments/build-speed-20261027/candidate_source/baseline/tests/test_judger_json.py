import importlib.util
from pathlib import Path


JUDGER_PATH = (
    Path(__file__).parents[1] / "rag-anything-experiments" / "utils" / "judger.py"
)
SPEC = importlib.util.spec_from_file_location("baseline_judger", JUDGER_PATH)
JUDGER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(JUDGER)


def test_parse_judge_response_accepts_json_fence():
    fence = chr(96) * 3
    score, reason = JUDGER.parse_judge_response(
        fence + 'json\n{"score": 1, "reason": "correct"}\n' + fence
    )
    assert score == 1
    assert reason == "correct"


def test_parse_judge_response_recovers_score_from_truncated_reason():
    score, reason = JUDGER.parse_judge_response(
        '{"score": 0, "reason": "The prediction misses a required "quoted label'
    )
    assert score == 0
    assert reason.startswith("The prediction")


def test_parse_judge_response_rejects_text_without_score():
    try:
        JUDGER.parse_judge_response("not json")
    except ValueError as exc:
        assert "binary score" in str(exc)
    else:
        raise AssertionError("missing score should not be guessed")
