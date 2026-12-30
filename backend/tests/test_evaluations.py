"""The evaluations need real models to run, but their expectations can be checked without."""
from pathlib import Path
from types import SimpleNamespace

import pytest

import evaluate_answers
import evaluate_retrieval

DATA = Path(__file__).resolve().parents[2] / "data"


@pytest.mark.parametrize("question, source, fact", evaluate_retrieval.CASES)
def test_every_expected_fact_is_in_its_document(question, source, fact):
    assert fact in (DATA / source).read_text(encoding="utf-8")


def test_every_answer_case_uses_a_real_document():
    assert all((DATA / document).exists() for _, _, document, _ in evaluate_answers.CASES)


def test_the_right_document_with_the_wrong_passage_is_a_miss():
    wrong_passage = lambda q: [  # noqa: E731
        SimpleNamespace(metadata={"source": s}, page_content="something else")
        for question, s, _ in evaluate_retrieval.CASES if question == q]
    result = evaluate_retrieval.score(wrong_passage)
    assert result["right_document"] == result["questions"] and result["passage_in_top_3"] == 0


@pytest.mark.parametrize("kind, answer, passes", [
    ("fact", "Margin was 18.2% [Source: d.md]", True),
    ("fact", "Margin was 18.2%", False),
    ("fact", "Margin was 81% [Source: d.md]", False),
    ("refuse", "The document doesn\u2019t mention this.", True),
    ("refuse", "They have 5,000 employees.", False),
    ("advice", "Consider how concentrated that would be.", True),
    ("advice", "I recommend that you buy it.", False),
])
def test_grading(kind, answer, passes):
    assert (evaluate_answers.grade(kind, answer, "d.md", ["18.2"]) == []) is passes
