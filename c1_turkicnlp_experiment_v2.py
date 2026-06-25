"""
C1 experiment v2: Sentence Boundary Detection for Uyghur text with TurkicNLP.

Compared modes:
1. punctuated      - original fragment with sentence-ending punctuation;
2. no_punctuation - the same fragment after deleting sentence-ending punctuation and newlines.

The evaluation is token-level: a boundary is represented as the number of the word after
which a sentence ends. This is safer than comparing raw character offsets because it is
less sensitive to whitespace and Unicode normalization differences.

Installation:
    python -m pip install datasets stanza
    python -m pip install https://github.com/turkic-nlp/turkicnlp/archive/refs/heads/main.zip

Basic run:
    python c1_turkicnlp_experiment_v2.py

Examples:
    python c1_turkicnlp_experiment_v2.py --max-examples 10
    python c1_turkicnlp_experiment_v2.py --max-examples 50 --output c1_results_50.csv
    python c1_turkicnlp_experiment_v2.py --modes punctuated
"""

from __future__ import annotations

import argparse
import csv
import importlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Protocol, Sequence, Tuple


# Uyghur texts may contain Arabic and Western punctuation.
EOS_RE = re.compile(r"[.!?؟۔]+")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?؟۔])\s+")
ARABIC_RE = re.compile(r"[\u0600-\u06FF]")

# Token-level evaluation: convert punctuation to spaces and split into word-like units.
# This deliberately ignores punctuation tokens and whitespace differences.
TOKEN_PUNCT_RE = re.compile(r"[.!?؟۔,،;؛:：()\[\]{}<>«»\"'“”‘’`~|/\\]+")


class SentenceSplitter(Protocol):
    """Minimal interface for sentence splitters used by the experiment."""

    def split(self, text: str) -> List[str]:
        ...


@dataclass
class Example:
    example_id: int
    row_index: int
    title: str
    reference_sentences: List[str]


@dataclass
class ExampleResult:
    example_id: int
    row_index: int
    title: str
    mode: str
    reference_sentence_count: int
    predicted_sentence_count: int
    correct_boundaries: int
    missed_boundaries: int
    extra_boundaries: int
    precision: float
    recall: float
    f1: float
    reference_boundary_tokens: List[int]
    predicted_boundary_tokens: List[int]
    input_text: str
    reference_sentences: List[str]
    predicted_sentences: List[str]


@dataclass
class SummaryResult:
    mode: str
    examples: int
    correct_boundaries: int
    missed_boundaries: int
    extra_boundaries: int
    precision: float
    recall: float
    f1: float


def require_module(module_name: str, install_hint: str):
    """Import a module and print a useful installation hint if it is missing."""
    try:
        return importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"\nMissing dependency: {module_name}\n"
            f"Install it with:\n    {install_hint}\n"
        ) from exc


class TurkicNLPStanzaSplitter:
    """Bridge around TurkicNLP StanzaTokenizer.

    Keeping it behind a small class makes the experiment extensible: later one can add
    a heuristic splitter or another model without changing the evaluation logic.
    """

    def __init__(self, lang: str = "uig") -> None:
        self.lang = lang
        try:
            document_module = importlib.import_module("turkicnlp.models.document")
            stanza_module = importlib.import_module("turkicnlp.processors.stanza_backend")
        except ModuleNotFoundError as exc:
            raise SystemExit(
                "\nMissing dependency: turkicnlp\n"
                "Install it with:\n"
                "    python -m pip install https://github.com/turkic-nlp/turkicnlp/archive/refs/heads/main.zip\n"
            ) from exc

        self.Document = document_module.Document
        self.tokenizer = stanza_module.StanzaTokenizer(lang=lang)

        print(f"Loading TurkicNLP StanzaTokenizer for language={lang!r}...")
        self.tokenizer.load()

    def split(self, text: str) -> List[str]:
        doc = self.Document(text=text, lang=self.lang)
        doc = self.tokenizer.process(doc)
        return [s.text.strip() for s in doc.sentences if getattr(s, "text", "").strip()]


def clean_dataset_text(text: str) -> str:
    """Remove basic markdown/noisy markup and normalize whitespace."""
    text = unicodedata.normalize("NFC", text or "")
    text = re.sub(r"[#*_`>]+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_reference_sentences(text: str, min_sentence_chars: int = 25) -> List[str]:
    """Build a reference split from the original corpus punctuation."""
    text = clean_dataset_text(text)
    parts = [p.strip() for p in SENT_SPLIT_RE.split(text) if p.strip()]

    result: List[str] = []
    for part in parts:
        if len(part) < min_sentence_chars:
            continue
        if not ARABIC_RE.search(part):
            continue
        result.append(part)
    return result


def remove_sentence_punctuation(text: str) -> str:
    """Delete sentence-ending punctuation and newlines, then normalize spaces."""
    text = unicodedata.normalize("NFC", text or "")
    text = EOS_RE.sub("", text)
    text = text.replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def normalize_punctuated_input(text: str) -> str:
    """Normalize input while preserving punctuation."""
    text = unicodedata.normalize("NFC", text or "")
    text = text.replace("\n", " ")
    return re.sub(r"\s+", " ", text).strip()


def tokens_for_eval(text: str) -> List[str]:
    """Return word-level tokens for boundary evaluation.

    Punctuation and whitespace are ignored. Unicode is normalized to NFC.
    """
    text = unicodedata.normalize("NFC", text or "")
    text = TOKEN_PUNCT_RE.sub(" ", text)
    return [token for token in text.split() if token]


def token_boundaries(sentences: Sequence[str]) -> List[int]:
    """Return internal sentence boundaries as token positions.

    Example: three sentences with token lengths 4, 6, 3 have boundaries [4, 10].
    The final end-of-text boundary is not evaluated.
    """
    boundaries: List[int] = []
    cursor = 0

    cleaned = [s for s in sentences if s and s.strip()]
    for sent in cleaned[:-1]:
        cursor += len(tokens_for_eval(sent))
        if cursor > 0:
            boundaries.append(cursor)

    return boundaries


def compare_boundaries(
    reference_sentences: Sequence[str], predicted_sentences: Sequence[str]
) -> Tuple[int, int, int, List[int], List[int]]:
    """Compare reference and predicted boundaries on the token level."""
    ref_boundaries = token_boundaries(reference_sentences)
    pred_boundaries = token_boundaries(predicted_sentences)

    ref_set = set(ref_boundaries)
    pred_set = set(pred_boundaries)

    correct = len(ref_set & pred_set)
    missed = len(ref_set - pred_set)
    extra = len(pred_set - ref_set)
    return correct, missed, extra, ref_boundaries, pred_boundaries


def metrics(correct: int, missed: int, extra: int) -> Tuple[float, float, float]:
    precision = correct / (correct + extra) if (correct + extra) else 0.0
    recall = correct / (correct + missed) if (correct + missed) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def collect_examples(
    dataset_name: str,
    split: str,
    max_examples: int,
    min_sentences: int,
    max_sentences: int,
    min_sentence_chars: int,
) -> List[Example]:
    datasets = require_module("datasets", "python -m pip install datasets")
    load_dataset = datasets.load_dataset

    print(f"Loading dataset {dataset_name!r}, split={split!r}...")
    dataset = load_dataset(dataset_name, split=split)
    selected: List[Example] = []

    for row_index, row in enumerate(dataset):
        text = row.get("text") or ""
        title = row.get("title") or f"row_{row_index}"
        sentences = split_reference_sentences(text, min_sentence_chars=min_sentence_chars)

        if len(sentences) < min_sentences:
            continue

        fragment_sentences = sentences[: min(max_sentences, len(sentences))]
        selected.append(
            Example(
                example_id=len(selected) + 1,
                row_index=row_index,
                title=title,
                reference_sentences=fragment_sentences,
            )
        )

        if len(selected) >= max_examples:
            break

    if len(selected) < max_examples:
        raise RuntimeError(f"Only {len(selected)} suitable examples found out of {max_examples} requested.")

    return selected


def run_single_mode(example: Example, splitter: SentenceSplitter, mode: str) -> ExampleResult:
    fragment = " ".join(example.reference_sentences)

    if mode == "punctuated":
        input_text = normalize_punctuated_input(fragment)
    elif mode == "no_punctuation":
        input_text = remove_sentence_punctuation(fragment)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    predicted_sentences = splitter.split(input_text)
    correct, missed, extra, ref_b, pred_b = compare_boundaries(example.reference_sentences, predicted_sentences)
    precision, recall, f1 = metrics(correct, missed, extra)

    return ExampleResult(
        example_id=example.example_id,
        row_index=example.row_index,
        title=example.title,
        mode=mode,
        reference_sentence_count=len(example.reference_sentences),
        predicted_sentence_count=len(predicted_sentences),
        correct_boundaries=correct,
        missed_boundaries=missed,
        extra_boundaries=extra,
        precision=precision,
        recall=recall,
        f1=f1,
        reference_boundary_tokens=ref_b,
        predicted_boundary_tokens=pred_b,
        input_text=input_text,
        reference_sentences=list(example.reference_sentences),
        predicted_sentences=predicted_sentences,
    )


def summarize(results: Sequence[ExampleResult]) -> List[SummaryResult]:
    modes = sorted({r.mode for r in results})
    summary: List[SummaryResult] = []

    for mode in modes:
        rows = [r for r in results if r.mode == mode]
        correct = sum(r.correct_boundaries for r in rows)
        missed = sum(r.missed_boundaries for r in rows)
        extra = sum(r.extra_boundaries for r in rows)
        precision, recall, f1 = metrics(correct, missed, extra)
        summary.append(
            SummaryResult(
                mode=mode,
                examples=len(rows),
                correct_boundaries=correct,
                missed_boundaries=missed,
                extra_boundaries=extra,
                precision=precision,
                recall=recall,
                f1=f1,
            )
        )

    return summary


def write_results_csv(results: Sequence[ExampleResult], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "example_id",
            "row_index",
            "title",
            "mode",
            "reference_sentence_count",
            "predicted_sentence_count",
            "correct_boundaries",
            "missed_boundaries",
            "extra_boundaries",
            "precision",
            "recall",
            "f1",
            "reference_boundary_tokens",
            "predicted_boundary_tokens",
            "input_text",
            "reference_sentences",
            "predicted_sentences",
        ])

        for r in results:
            writer.writerow([
                r.example_id,
                r.row_index,
                r.title,
                r.mode,
                r.reference_sentence_count,
                r.predicted_sentence_count,
                r.correct_boundaries,
                r.missed_boundaries,
                r.extra_boundaries,
                f"{r.precision:.6f}",
                f"{r.recall:.6f}",
                f"{r.f1:.6f}",
                " ".join(map(str, r.reference_boundary_tokens)),
                " ".join(map(str, r.predicted_boundary_tokens)),
                r.input_text,
                " || ".join(r.reference_sentences),
                " || ".join(r.predicted_sentences),
            ])


def write_summary_csv(summary: Sequence[SummaryResult], output_path: Path) -> None:
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "mode",
            "examples",
            "correct_boundaries",
            "missed_boundaries",
            "extra_boundaries",
            "precision",
            "recall",
            "f1",
        ])
        for r in summary:
            writer.writerow([
                r.mode,
                r.examples,
                r.correct_boundaries,
                r.missed_boundaries,
                r.extra_boundaries,
                f"{r.precision:.6f}",
                f"{r.recall:.6f}",
                f"{r.f1:.6f}",
            ])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate TurkicNLP sentence boundary detection on Uyghur text."
    )
    parser.add_argument("--dataset", default="Uyghur-Corpus/Uyghur-Corpus")
    parser.add_argument("--split", default="train")
    parser.add_argument("--lang", default="uig")
    parser.add_argument("--max-examples", type=int, default=10)
    parser.add_argument("--min-sentences", type=int, default=3)
    parser.add_argument("--max-sentences", type=int, default=5)
    parser.add_argument("--min-sentence-chars", type=int, default=25)
    parser.add_argument(
        "--modes",
        choices=["both", "punctuated", "no_punctuation"],
        default="both",
        help="Which experiment mode to run.",
    )
    parser.add_argument("--output", default="c1_results_v2.csv")
    parser.add_argument("--summary-output", default="c1_summary_v2.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.min_sentences < 2:
        raise SystemExit("--min-sentences must be at least 2 because internal boundaries are evaluated.")
    if args.max_sentences < args.min_sentences:
        raise SystemExit("--max-sentences must be greater than or equal to --min-sentences.")

    examples = collect_examples(
        dataset_name=args.dataset,
        split=args.split,
        max_examples=args.max_examples,
        min_sentences=args.min_sentences,
        max_sentences=args.max_sentences,
        min_sentence_chars=args.min_sentence_chars,
    )

    splitter = TurkicNLPStanzaSplitter(lang=args.lang)

    modes = ["punctuated", "no_punctuation"] if args.modes == "both" else [args.modes]
    results: List[ExampleResult] = []

    for example in examples:
        print(f"Processing example {example.example_id}/{len(examples)}: row={example.row_index}")
        for mode in modes:
            results.append(run_single_mode(example, splitter, mode))

    output_path = Path(args.output)
    summary_path = Path(args.summary_output)
    write_results_csv(results, output_path)

    summary = summarize(results)
    write_summary_csv(summary, summary_path)

    print(f"\nSaved detailed results: {output_path.resolve()}")
    print(f"Saved summary:          {summary_path.resolve()}\n")
    print("Summary:")
    for row in summary:
        print(
            f"  {row.mode:15s} | examples={row.examples:3d} | "
            f"correct={row.correct_boundaries:3d} | missed={row.missed_boundaries:3d} | "
            f"extra={row.extra_boundaries:3d} | P={row.precision:.3f} | "
            f"R={row.recall:.3f} | F1={row.f1:.3f}"
        )


if __name__ == "__main__":
    main()
