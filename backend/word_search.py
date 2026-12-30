"""Scores texts by the words they share with a question (BM25).

The vector search matches meaning, and in a long report hundreds of passages mean nearly the same
thing. The one naming the right plant, person or amount then misses the shortlist, although its
words match exactly.
"""
import math
import re
from collections import Counter

STOP_WORDS = set(
    "a about an and any are as at be been by can could did do does for from had has have how if in "
    "into is it its many me much no not of on or our over per should tell than that the their them "
    "there they this to us was we were what when where which who whom whose why will with would you".split()
)
# Reports usually spell these out, and people asking about them usually don't.
SHORT_FORMS = {
    "r&d": "research development", "eps": "earnings per share", "capex": "capital expenditure",
    "fcf": "free cash flow", "m&a": "acquisition merger", "cogs": "cost goods sold",
    "sg&a": "selling general administrative", "ceo": "chief executive", "cfo": "chief financial",
}


def _pattern(word: str) -> str:
    """Matches a word and its endings, so that "impaired" finds "impairment"."""
    if len(word) < 5 or not word.isalpha():
        return rf"{re.escape(word)}s?(?!\w)"
    return re.sub(r"(?<=.{4})(?:ations?|itions?|ments?|ings?|ied|ies|ed|es|e|s|y)$", "", word) + r"[a-z]*"


def word_scores(question: str, texts: list[str]) -> list[float]:
    """One score per text, 0 when it shares no word with the question. Rare words count most."""
    words = re.findall(r"[a-z]&[a-z](?:&[a-z])?|[a-z0-9]+(?:[.,][0-9]+)*", question.lower())
    words += " ".join(SHORT_FORMS.get(word, "") for word in words).split()
    patterns = list(dict.fromkeys(_pattern(word) for word in words if word not in STOP_WORDS))
    if not patterns or not texts:
        return [0.0] * len(texts)

    finder = re.compile(r"(?<!\w)(?:" + "|".join(f"({pattern})" for pattern in patterns) + ")")
    counts = [Counter(match.lastindex for match in finder.finditer(text.lower())) for text in texts]
    found_in = Counter(word for count in counts for word in count)
    weight = {
        word: math.log(1 + (len(texts) - n + 0.5) / (n + 0.5)) for word, n in found_in.items()
    }
    average = sum(map(len, texts)) / len(texts) or 1
    return [
        sum(weight[word] * n * 2.2 / (n + 0.3 + 0.9 * len(text) / average) for word, n in count.items())
        for text, count in zip(texts, counts)
    ]
