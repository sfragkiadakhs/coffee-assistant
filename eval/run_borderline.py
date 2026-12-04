"""Run the borderline cases against the real bot and count how often each answer type is right.

Run from the repo root: uv run python -m eval.run_borderline
Costs real API calls: 9 cases x 3 runs = 27 questions (about $0.03).
"""
import csv

from coffee_assistant.evaluation import score_case
from coffee_assistant.rag import rag

RUNS = 3


def ask(question):
    return rag(question)["answer"]


def main():
    with open("eval/borderline_cases.csv", encoding="utf-8") as f:
        cases = list(csv.DictReader(f))

    total = 0
    for case in cases:
        hits = score_case(case["question"], case["expected"], ask, runs=RUNS)
        total += hits
        print(f"{hits}/{RUNS}  {case['expected']:<6}  {case['question']}")

    print(f"\nTotal: {total}/{len(cases) * RUNS}")


if __name__ == "__main__":
    main()
