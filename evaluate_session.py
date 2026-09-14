"""
Turns a session CSV (from src/session_logger.py) into concrete accuracy
numbers, using a simple sequence alignment against a known ground-truth
string you were trying to type during that session.

Usage:
    python evaluate_session.py data/sessions/session_20260913_101500.csv "the quick brown fox"

This gives you real numbers for the "what to evaluate" checklist in
README.md instead of eyeballing the console log.

Note: this is intentionally simple (Levenshtein-alignment based) --
it tells you insertions (false-positive taps), deletions (missed taps),
and substitutions (wrong-key/adjacent-key confusion), but it can't always
perfectly disambiguate *why* a given error happened. Treat it as a
directional signal, not a certified benchmark.
"""

import csv
import sys
from typing import List, Tuple


def load_session_chars(csv_path: str) -> List[str]:
    chars = []
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            c = row.get("matched_char", "")
            if c:
                chars.append(c)
    return chars


def edit_alignment(ground_truth: str, observed: List[str]) -> Tuple[int, int, int, int]:
    """
    Standard Levenshtein DP, but also returns the breakdown of operation
    types along one optimal alignment path.

    Returns: (substitutions, insertions, deletions, correct)
    """
    gt = list(ground_truth)
    obs = observed
    n, m = len(gt), len(obs)

    # dp[i][j] = edit distance between gt[:i] and obs[:j]
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt[i - 1] == obs[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion (missed tap / false negative)
                dp[i][j - 1] + 1,      # insertion (extra tap / false positive)
                dp[i - 1][j - 1] + cost,  # match or substitution
            )

    # Walk back to classify operations along one optimal path.
    i, j = n, m
    subs = ins = dele = correct = 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + (0 if gt[i - 1] == obs[j - 1] else 1):
            if gt[i - 1] == obs[j - 1]:
                correct += 1
            else:
                subs += 1
            i, j = i - 1, j - 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            dele += 1
            i -= 1
        else:
            ins += 1
            j -= 1

    return subs, ins, dele, correct


def main():
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <session_csv> <ground_truth_string>")
        sys.exit(1)

    csv_path, ground_truth = sys.argv[1], sys.argv[2]
    observed = load_session_chars(csv_path)
    subs, ins, dele, correct = edit_alignment(ground_truth, observed)

    total_intended = len(ground_truth)
    total_observed = len(observed)
    edits = subs + ins + dele
    accuracy = correct / total_intended if total_intended else 0.0

    print(f"Ground truth ({total_intended} chars): {ground_truth!r}")
    print(f"Observed     ({total_observed} chars): {''.join(observed)!r}")
    print()
    print(f"Correct taps:         {correct}")
    print(f"Substitutions (wrong-key / adjacent-key confusion): {subs}")
    print(f"Insertions (false-positive taps):    {ins}")
    print(f"Deletions (missed / false-negative taps): {dele}")
    print()
    print(f"Character accuracy: {accuracy:.1%}")
    print(f"Total edit distance: {edits}")


if __name__ == "__main__":
    main()
