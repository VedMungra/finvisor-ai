"""Does retrieval find the passage that holds the answer?

Each question names the document it should come from and a fact that must appear in the retrieved
text. Finding the right document but the wrong passage counts as a miss, because the model can
only answer from the text it is given.

Needs the sample documents (`python ingest.py`) and no API keys:

    python evaluate_retrieval.py
"""
import sys

CASES = [
    # (question, document, text the retrieved passage must contain)
    ("How much revenue did Apple make in its first fiscal quarter of 2024?", "Apple_Q1_2024_Earnings.md", "$119.6 billion"),
    ("How did iPad sales change?", "Apple_Q1_2024_Earnings.md", "$7.02 billion"),
    ("How many active devices does Apple have?", "Apple_Q1_2024_Earnings.md", "2.2 billion"),
    ("Which region's sales fell for Apple?", "Apple_Q1_2024_Earnings.md", "$20.82 billion"),
    ("When is the Apple dividend paid?", "Apple_Q1_2024_Earnings.md", "February 15, 2024"),
    ("How profitable was AWS?", "AMZN_Q3_2024_Earnings.md", "$9.8 billion"),
    ("What does Amazon expect to sell in the fourth quarter?", "AMZN_Q3_2024_Earnings.md", "$170 billion"),
    ("How fast is Google Cloud growing?", "GOOGL_Q4_2024_Earnings.md", "26%"),
    ("How much is Alphabet spending on data centers?", "GOOGL_Q4_2024_Earnings.md", "$10.5 billion"),
    ("What is JPMorgan's assets under management?", "JPM_Q4_2024_Earnings.md", "$3.5 trillion"),
    ("Is JPMorgan worried about commercial property loans?", "JPM_Q4_2024_Earnings.md", "commercial real estate stress"),
    ("How much money is the metaverse division losing?", "META_Q2_2025_Earnings.md", "$4.1 billion"),
    ("How many people use Meta's apps each day?", "META_Q2_2025_Earnings.md", "3.45 billion"),
    ("What is driving Azure's growth?", "MSFT_Q2_2025_Earnings.md", "28%"),
    ("How did Xbox do?", "MSFT_Q2_2025_Earnings.md", "32%"),
    ("What does NVIDIA forecast for next quarter?", "NVDA_Q1_2026_Earnings.md", "$30.5 billion"),
    ("How big is NVIDIA's car business?", "NVDA_Q1_2026_Earnings.md", "$380 million"),
    ("How many cars did Tesla hand over in all of 2025?", "tesla_q4_2025_earnings.md", "1.95 million"),
    ("How much battery storage did Tesla install?", "tesla_q4_2025_earnings.md", "5.8 GWh"),
    ("What are the humanoid robots doing?", "tesla_q4_2025_earnings.md", "battery cell sorting"),
    ("How much text can OmniMind read at once?", "sample_q1_earnings.md", "2 million tokens"),
    ("What did GlobalTech earn per share in Q1?", "sample_q1_earnings.md", "$4.25"),
    ("What buyback did GlobalTech approve in the second quarter?", "q2_earnings.md", "$2 billion"),
    ("What does GlobalTech expect in the third quarter?", "q2_earnings.md", "$17 billion"),
]


def score(retrieve) -> dict:
    """`retrieve(question)` returns documents, best first. Returns totals and the misses."""
    first = top = right_document = 0
    reciprocal = 0.0
    misses = []
    for question, source, fact in CASES:
        docs = retrieve(question)
        ranks = [
            n for n, d in enumerate(docs, 1)
            if d.metadata.get("source") == source and fact in d.page_content
        ]
        right_document += any(d.metadata.get("source") == source for d in docs)
        if ranks:
            top += 1
            first += ranks[0] == 1
            reciprocal += 1 / ranks[0]
        else:
            misses.append((question, [d.metadata.get("source") for d in docs]))
    n = len(CASES)
    return {"questions": n, "passage_first": first, "passage_in_top_3": top,
            "right_document": right_document, "mrr": reciprocal / n, "misses": misses}


def main() -> int:
    from retriever import get_retriever_instance

    result = score(get_retriever_instance().invoke)
    n = result["questions"]
    print(f"Questions:              {n}")
    print(f"Right passage, first:   {result['passage_first']}/{n}")
    print(f"Right passage, top 3:   {result['passage_in_top_3']}/{n}")
    print(f"Right document, top 3:  {result['right_document']}/{n}")
    print(f"Mean reciprocal rank:   {result['mrr']:.3f}")
    for question, got in result["misses"]:
        print(f"  MISS  {question}  (got {got})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
