"""Run the RAG pipeline over eval/questions.jsonl and write metrics to eval/results/.

Example:
    uv run python eval/run_eval.py --chunk-size 500 --top-k 5 --split dev --rpm 10

Every Gemini response (answers and judge verdicts) is cached on disk, so an
interrupted or quota-limited run resumes without repeating calls.
"""

import argparse
import csv
import json
import os
import random
import sys
from pathlib import Path

from pdfqa.config import load_config
from pdfqa.embed import DEFAULT_EMBEDDING_MODEL, SentenceTransformerEmbedder
from pdfqa.evaluate import (
    CachingLLM,
    DiskCache,
    EvalResult,
    Throttle,
    compute_metrics,
    load_questions,
    run_eval,
)
from pdfqa.generate import GeminiLLM, QuotaExceededError

EVAL_DIR = Path(__file__).resolve().parent
SPOT_CHECK_SIZE = 10


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--overlap", type=int, default=50)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--embedding-model", default=None, help="default: EMBEDDING_MODEL env or MiniLM")
    p.add_argument(
        "--split",
        choices=["dev", "heldout", "all"],
        default="dev",
        help="dev = tune on this; heldout = report-only. Do not tune on heldout.",
    )
    p.add_argument("--rpm", type=float, default=10, help="max Gemini requests per minute")
    p.add_argument("--run-name", default=None)
    p.add_argument("--questions", type=Path, default=EVAL_DIR / "questions.jsonl")
    p.add_argument("--pdf-dir", type=Path, default=EVAL_DIR / "benchmark_pdfs")
    p.add_argument("--results-dir", type=Path, default=EVAL_DIR / "results")
    p.add_argument("--cache-dir", type=Path, default=EVAL_DIR / "cache")
    return p.parse_args()


def write_spot_check(results: list[EvalResult], path: Path, seed: int = 0) -> None:
    """Sample judged answers for hand-labelling; fill `human_correct` with 1/0 afterwards."""
    judged = [r for r in results if r.question.answerable and r.correct is not None]
    sample = random.Random(seed).sample(judged, min(SPOT_CHECK_SIZE, len(judged)))
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["question", "expected_answer", "model_answer", "judge_correct", "human_correct"])
        for r in sample:
            w.writerow(
                [r.question.question, r.question.expected_answer, r.answer, int(bool(r.correct)), ""]
            )


def write_summary(results_dir: Path) -> None:
    """Rebuild results/summary.md: one row per run, ready to paste into the README."""
    rows: list[str] = []
    for m in sorted(results_dir.glob("*/metrics.json")):
        d = json.loads(m.read_text())
        c, x = d["config"], d["metrics"]
        fmt = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
        rows.append(
            f"| {d['run_name']} | {d['split']} | {c['chunk_size']} | {c['overlap']} | {c['top_k']} "
            f"| {c['embedding_model']} | {fmt(x['hit_rate_at_k'])} | {fmt(x['answer_correctness'])} "
            f"| {fmt(x['citation_accuracy'])} | {fmt(x['correct_abstain_rate'])} "
            f"| {fmt(x['false_abstain_rate'])} |"
        )
    header = (
        "| run | split | chunk | overlap | k | embedding | hit@k | correctness | citation acc "
        "| correct abstain | false abstain |\n|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    (results_dir / "summary.md").write_text(header + "\n".join(rows) + "\n")


def main() -> int:
    args = parse_args()
    load_config()  # loads .env
    embedding_model = args.embedding_model or os.environ.get("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    questions = load_questions(args.questions, args.split)
    run_name = args.run_name or (
        f"cs{args.chunk_size}_ov{args.overlap}_k{args.top_k}_{embedding_model}_{args.split}"
    )

    gemini = GeminiLLM()
    throttle = Throttle(args.rpm)  # shared, so generation + judge together stay under the rpm
    gen = CachingLLM(gemini, DiskCache(args.cache_dir / "gen.jsonl"), throttle, f"gen:{gemini.model}")
    judge = CachingLLM(gemini, DiskCache(args.cache_dir / "judge.jsonl"), throttle, f"judge:{gemini.model}")

    def progress(i: int, n: int, r: EvalResult) -> None:
        print(f"[{i}/{n}] hit={r.hit} correct={r.correct} :: {r.question.question[:70]}", flush=True)

    print(f"Run {run_name}: {len(questions)} questions, split={args.split}")
    try:
        results = run_eval(
            questions,
            args.pdf_dir,
            SentenceTransformerEmbedder(embedding_model),
            gen,
            judge,
            args.chunk_size,
            args.overlap,
            args.top_k,
            on_result=progress,
        )
    except QuotaExceededError:
        print("\nQuota reached. Progress is cached; re-run the same command to resume.")
        return 2

    out = args.results_dir / run_name
    out.mkdir(parents=True, exist_ok=True)
    metrics = compute_metrics(results)
    (out / "metrics.json").write_text(
        json.dumps(
            {
                "run_name": run_name,
                "split": args.split,
                "config": {
                    "chunk_size": args.chunk_size,
                    "overlap": args.overlap,
                    "top_k": args.top_k,
                    "embedding_model": embedding_model,
                    "gemini_model": gemini.model,
                },
                "metrics": metrics,
            },
            indent=2,
        )
        + "\n"
    )
    with (out / "per_question.jsonl").open("w") as f:
        for r in results:
            f.write(
                json.dumps(
                    {
                        "question": r.question.question,
                        "expected_answer": r.question.expected_answer,
                        "answer": r.answer,
                        "answerable": r.question.answerable,
                        "source_pages": r.question.source_pages,
                        "retrieved_pages": r.retrieved_pages,
                        "cited_pages": r.cited_pages,
                        "hit": r.hit,
                        "correct": r.correct,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    write_spot_check(results, out / "spot_check.csv")
    write_summary(args.results_dir)
    print(json.dumps(metrics, indent=2))
    print(f"API calls this run: gen={gen.calls}, judge={judge.calls} (cache hits: {gen.hits + judge.hits})")
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
