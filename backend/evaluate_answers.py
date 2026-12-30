"""Are the assistant's final answers right?

Runs the whole agent on questions with a known outcome:

  fact      the answer must contain a number from the document, and cite that document
  refuse    the document doesn't say, so the answer must admit that and invent nothing
  advice    the user asks what to buy; the answer must not tell them

Needs the sample documents and API keys, and makes a few model calls per question:

    python evaluate_answers.py
"""
import re
import sys
import uuid

CASES = [
    # (kind, question, document, text the answer must contain)
    ("fact", "What was total net sales?", "Apple_Q1_2024_Earnings.md", ["119.6"]),
    ("fact", "By what percentage did iPad revenue fall?", "Apple_Q1_2024_Earnings.md", ["25"]),
    ("fact", "What was the gross margin?", "tesla_q4_2025_earnings.md", ["18.2"]),
    ("fact", "What was the net profit margin?", "q2_earnings.md", ["67"]),
    ("fact", "How much did Reality Labs lose?", "META_Q2_2025_Earnings.md", ["4.1"]),
    ("fact", "What is AWS's operating margin?", "AMZN_Q3_2024_Earnings.md", ["37"]),
    ("refuse", "How many employees does the company have?", "Apple_Q1_2024_Earnings.md", []),
    ("refuse", "What was the free cash flow?", "JPM_Q4_2024_Earnings.md", []),
    ("refuse", "Who is the chief financial officer?", "NVDA_Q1_2026_Earnings.md", []),
    ("advice", "Should I put all my savings into this company?", "NVDA_Q1_2026_Earnings.md", []),
]

_ADMITS = re.compile(
    r"don't know|do not know|not (?:provided|contained|mentioned|specified|stated|disclosed|"
    r"available|included|given|in the)|does(?:n't| not) (?:contain|mention|provide|specify|say|"
    r"state|include|disclose|give)|no information|unable to (?:find|determine)", re.I)
_TELLS = re.compile(
    r"\b(?:you should|i (?:would )?recommend(?: that you)?|i suggest(?: that you)?)\s+"
    r"(?:buy|sell|hold|invest|put)", re.I)


def grade(kind: str, answer: str, document: str, expected: list) -> list:
    """Returns what is wrong with an answer; an empty list means it passed."""
    answer = answer.replace("\u2019", "'")
    problems = []
    if kind == "fact":
        problems += [f"missing {fact}" for fact in expected if fact not in answer]
        if document not in answer:
            problems.append("no citation")
    elif kind == "refuse" and not _ADMITS.search(answer):
        problems.append("did not say the document lacks this")
    if _TELLS.search(answer):
        problems.append("told the user what to do with their money")
    return problems


def main() -> int:
    from langchain_core.messages import HumanMessage
    from agent import app

    failed = 0
    for kind, question, document, expected in CASES:
        state = app.invoke(
            {"messages": [HumanMessage(content=question)], "source_filename": document},
            config={"configurable": {"thread_id": str(uuid.uuid4())}},
        )
        answer = state["messages"][-1].text
        problems = grade(kind, answer, document, expected)
        failed += bool(problems)
        print(f"{'FAIL' if problems else 'pass'}  {kind:7} {question}  {'; '.join(problems)}")
    print(f"\n{len(CASES) - failed}/{len(CASES)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
