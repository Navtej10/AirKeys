"""
Turns a session CSV (from src/session_logger.py) into concrete character and
word accuracy numbers against a known ground-truth string.

Usage:
    python evaluate_session.py data/sessions/session_20260913_101500.csv "the quick brown fox"

Supports both raw matched_char evaluation and raw-vs-decoded comparison when
commit rows carry `decoded_text`.
"""

import csv
from collections import Counter
import sys
from typing import Dict, List, Tuple


def _apply_token(buf: List[str], token: str):
    if token == "SPACE":
        buf.append(" ")
    elif token == "ENTER":
        buf.append("\n")
    elif token == "BACKSPACE":
        if buf:
            buf.pop()
    else:
        buf.extend(list(token))


def load_session_streams(csv_path: str) -> Tuple[List[str], List[str], bool, Dict[str, int]]:
    """
    Reconstruct (raw_chars, decoded_chars, has_decoded_commits, fusion_counts)
    from a session CSV.
    """
    raw_buf: List[str] = []
    decoded_buf: List[str] = []
    active_word_start = 0
    has_decoded_commits = False
    fusion_counts: Counter = Counter()

    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mode = (row.get("fusion_mode") or "").strip()
            if mode:
                fusion_counts[mode] += 1

            c = row.get("matched_char", "")
            if not c:
                continue

            event_type = (row.get("event_type") or "tap").strip()
            decoded_text = row.get("decoded_text", "")

            _apply_token(raw_buf, c)

            if event_type == "commit" and c in {"SPACE", "ENTER"}:
                if decoded_text != "":
                    has_decoded_commits = True
                    decoded_buf = decoded_buf[:active_word_start] + list(decoded_text)
                _apply_token(decoded_buf, c)
                active_word_start = len(decoded_buf)
            else:
                _apply_token(decoded_buf, c)
                if c in {"SPACE", "ENTER"}:
                    active_word_start = len(decoded_buf)

    return raw_buf, decoded_buf, has_decoded_commits, dict(fusion_counts)


def load_session_chars(csv_path: str) -> List[str]:
    """Return reconstructed raw character stream (backward-compatible helper)."""
    raw_buf, _, _, _ = load_session_streams(csv_path)
    return raw_buf


def edit_alignment(ground_truth: str, observed: List[str]) -> Tuple[int, int, int, int]:
    """
    Standard Levenshtein DP along one optimal alignment path.

    Returns: (substitutions, insertions, deletions, correct)
    """
    gt = list(ground_truth)
    obs = observed
    n, m = len(gt), len(obs)

    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if gt[i - 1] == obs[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )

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


def word_accuracy(ground_truth: str, observed_chars: List[str]) -> Tuple[int, int, float]:
    """Compare whitespace-split words using edit_alignment. Returns (correct_words, total_words, acc)."""
    gt_words = ground_truth.split()
    obs_words = "".join(observed_chars).split()
    if not gt_words:
        return 0, 0, 0.0
    _, _, _, correct = edit_alignment(gt_words, obs_words)  # type: ignore[arg-type]
    return correct, len(gt_words), correct / len(gt_words)


def _print_report(label: str, ground_truth: str, observed: List[str]):
    subs, ins, dele, correct = edit_alignment(ground_truth, observed)
    total_intended = len(ground_truth)
    accuracy = correct / total_intended if total_intended else 0.0
    w_corr, w_total, w_acc = word_accuracy(ground_truth, observed)

    print(f"=== {label} ===")
    print(f"Observed     ({len(observed)} chars): {''.join(observed)!r}")
    print(f"Correct chars: {correct}/{total_intended} ({accuracy:.1%})")
    print(f"Substitutions: {subs} | Insertions: {ins} | Deletions: {dele}")
    print(f"Word accuracy: {w_corr}/{w_total} ({w_acc:.1%})")
    print(f"Total edit distance: {subs + ins + dele}")
    print()


def main():
    if len(sys.argv) != 3:
        print(f"Usage: python {sys.argv[0]} <session_csv> <ground_truth_string>")
        sys.exit(1)

    csv_path, ground_truth = sys.argv[1], sys.argv[2]
    raw_chars, decoded_chars, has_decoded, fusion_counts = load_session_streams(csv_path)

    print(f"Ground truth ({len(ground_truth)} chars): {ground_truth!r}\n")
    _print_report("Raw Keystrokes", ground_truth, raw_chars)
    if has_decoded:
        _print_report("Decoded Output", ground_truth, decoded_chars)
    if fusion_counts:
        print(f"Fusion modes: {fusion_counts}")


if __name__ == "__main__":
    main()
