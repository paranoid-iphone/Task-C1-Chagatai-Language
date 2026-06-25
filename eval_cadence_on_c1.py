"""
Evaluate ai4bharat/Cadence on the same C1 no-punctuation inputs.

Before running, accept the model conditions on Hugging Face and login:
    huggingface-cli login

Install:
    python -m pip install cadence-punctuation

Run:
    python eval_cadence_on_c1.py --input c1_results_v2.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import unicodedata
from pathlib import Path
from typing import Sequence


EOS_RE = re.compile(r"(?<=[.!?؟۔।])\s+")
TOKEN_PUNCT_RE = re.compile(r"[.!?؟۔।,،;؛:：()\[\]{}<>«»\"'“”‘’`~|/\\]+")


def tokens_for_eval(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text or "")
    text = TOKEN_PUNCT_RE.sub(" ", text)
    return [token for token in text.split() if token]


def split_sentences(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"\s+", " ", text).strip()
    return [part.strip() for part in EOS_RE.split(text) if part.strip()]


def token_boundaries(sentences: Sequence[str]) -> list[int]:
    boundaries: list[int] = []
    cursor = 0
    cleaned = [s for s in sentences if s and s.strip()]

    for sent in cleaned[:-1]:
        cursor += len(tokens_for_eval(sent))
        if cursor > 0:
            boundaries.append(cursor)

    return boundaries


def metrics(correct: int, missed: int, extra: int) -> tuple[float, float, float]:
    precision = correct / (correct + extra) if (correct + extra) else 0.0
    recall = correct / (correct + missed) if (correct + missed) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def compare(reference_sentences: Sequence[str], predicted_sentences: Sequence[str]):
    ref = token_boundaries(reference_sentences)
    pred = token_boundaries(predicted_sentences)
    ref_set = set(ref)
    pred_set = set(pred)
    return (
        len(ref_set & pred_set),
        len(ref_set - pred_set),
        len(pred_set - ref_set),
        ref,
        pred,
    )


def load_no_punctuation_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return [row for row in rows if row["mode"] == "no_punctuation"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Cadence on C1 inputs.")
    parser.add_argument("--input", default="c1_results_v2.csv")
    parser.add_argument("--output", default="c1_cadence_results.csv")
    parser.add_argument("--summary-output", default="c1_cadence_summary.csv")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--cpu", action="store_true", default=True)
    args = parser.parse_args()

    from cadence import PunctuationModel

    model = PunctuationModel(
        model="Cadence",
        model_path=args.model_path,
        cpu=args.cpu,
        verbose=False,
    )

    rows = load_no_punctuation_rows(Path(args.input))
    inputs = [row["input_text"] for row in rows]
    punctuated = model.punctuate(inputs, batch_size=args.batch_size)

    results = []
    totals = {"correct": 0, "missed": 0, "extra": 0}

    for row, restored in zip(rows, punctuated):
        reference_sentences = row["reference_sentences"].split(" || ")
        predicted_sentences = split_sentences(restored)
        correct, missed, extra, ref_b, pred_b = compare(reference_sentences, predicted_sentences)
        precision, recall, f1 = metrics(correct, missed, extra)

        totals["correct"] += correct
        totals["missed"] += missed
        totals["extra"] += extra

        results.append({
            "example_id": row["example_id"],
            "row_index": row["row_index"],
            "model": "ai4bharat/Cadence",
            "reference_sentence_count": len(reference_sentences),
            "predicted_sentence_count": len(predicted_sentences),
            "correct_boundaries": correct,
            "missed_boundaries": missed,
            "extra_boundaries": extra,
            "precision": f"{precision:.6f}",
            "recall": f"{recall:.6f}",
            "f1": f"{f1:.6f}",
            "reference_boundary_tokens": " ".join(map(str, ref_b)),
            "predicted_boundary_tokens": " ".join(map(str, pred_b)),
            "input_text": row["input_text"],
            "restored_text": restored,
            "predicted_sentences": " || ".join(predicted_sentences),
        })

    with Path(args.output).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    precision, recall, f1 = metrics(totals["correct"], totals["missed"], totals["extra"])
    with Path(args.summary_output).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", "examples", "correct_boundaries", "missed_boundaries", "extra_boundaries", "precision", "recall", "f1"])
        writer.writerow([
            "ai4bharat/Cadence",
            len(rows),
            totals["correct"],
            totals["missed"],
            totals["extra"],
            f"{precision:.6f}",
            f"{recall:.6f}",
            f"{f1:.6f}",
        ])

    print(
        f"Cadence | examples={len(rows)} | correct={totals['correct']} | "
        f"missed={totals['missed']} | extra={totals['extra']} | "
        f"P={precision:.3f} | R={recall:.3f} | F1={f1:.3f}"
    )


if __name__ == "__main__":
    main()
