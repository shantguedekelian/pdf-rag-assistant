"""Evaluation logic: questions, caching, throttling, LLM judge, and metrics.

`eval/run_eval.py` is a thin CLI over this module. Everything here is testable
with fakes, so tests need no network or API key.
"""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from chromadb.api.models.Collection import Collection

from pdfqa import store
from pdfqa.embed import Embedder
from pdfqa.generate import LLM
from pdfqa.pipeline import ask, index_pdf

# ---------- data ----------


@dataclass(frozen=True)
class Question:
    question: str
    expected_answer: str
    source_pdf: str
    # 1-indexed PDF pages (not printed page numbers) that contain the answer; the first is
    # the primary page. Empty if unanswerable. Several pages count when the fact repeats.
    source_pages: list[int]
    answerable: bool
    split: str  # "dev" (free to tune on) or "heldout" (report only)


@dataclass(frozen=True)
class EvalResult:
    question: Question
    answer: str
    abstained: bool
    cited_pages: list[int]
    retrieved_pages: list[int]
    hit: bool | None  # answerable only: any acceptable source page is among the top-k retrieved
    correct: bool | None  # answerable: judge verdict; unanswerable: abstained. None = judge failed


def load_questions(path: Path, split: str = "all") -> list[Question]:
    questions: list[Question] = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        questions.append(
            Question(
                question=d["question"],
                expected_answer=d["expected_answer"],
                source_pdf=d["source_pdf"],
                source_pages=d["source_pages"],
                answerable=d["answerable"],
                split=d["split"],
            )
        )
    if split != "all":
        questions = [q for q in questions if q.split == split]
    return questions


# ---------- caching and throttling ----------


def make_key(*parts: str) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


class DiskCache:
    """Append-only JSONL cache. Every put is flushed, so an interrupted run resumes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._data: dict[str, str] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._data[rec["key"]] = rec["value"]

    def get(self, key: str) -> str | None:
        return self._data.get(key)

    def put(self, key: str, value: str) -> None:
        self._data[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps({"key": key, "value": value}) + "\n")


class Throttle:
    """Keeps real API calls at least 60/rpm seconds apart."""

    def __init__(
        self,
        rpm: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.interval = 60.0 / rpm
        self._clock = clock
        self._sleep = sleep
        self._last: float | None = None

    def wait(self) -> None:
        if self._last is not None:
            remaining = self.interval - (self._clock() - self._last)
            if remaining > 0:
                self._sleep(remaining)
        self._last = self._clock()


class CachingLLM:
    """Wraps an LLM: identical prompts are answered from disk; real calls are throttled.

    The key is a hash of (namespace, prompt). The prompt embeds the question and the
    retrieved chunks, so it changes whenever chunk size, overlap, top-k, or the
    embedding model change what is retrieved, and cache entries never go stale.
    """

    def __init__(self, inner: LLM, cache: DiskCache, throttle: Throttle, namespace: str) -> None:
        self.inner = inner
        self.cache = cache
        self.throttle = throttle
        self.namespace = namespace  # e.g. "gen:<model>" or "judge:<model>"
        self.calls = 0
        self.hits = 0

    def complete(self, prompt: str) -> str:
        key = make_key(self.namespace, prompt)
        cached = self.cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached
        self.throttle.wait()
        text = self.inner.complete(prompt)
        self.cache.put(key, text)
        self.calls += 1
        return text


# ---------- judge ----------


def build_judge_prompt(question: str, expected: str, answer: str) -> str:
    return (
        "You are grading an answer to a question about a document.\n"
        "Compare the candidate answer to the reference answer. The candidate is CORRECT if "
        "it states the same key facts as the reference; extra detail, different wording, "
        "and page citations like (p. 3) are fine. It is INCORRECT if it contradicts the "
        "reference, omits the key fact, or says it does not know.\n\n"
        f"Question: {question}\n"
        f"Reference answer: {expected}\n"
        f"Candidate answer: {answer}\n\n"
        "Reply with exactly one word: CORRECT or INCORRECT."
    )


def parse_verdict(text: str) -> bool | None:
    """True/False for CORRECT/INCORRECT, None if the judge reply is unusable."""
    words = text.strip().upper().split()
    if not words:
        return None
    first = words[0].strip(".,:;*\"'")
    if first == "CORRECT":
        return True
    if first == "INCORRECT":
        return False
    return None


# ---------- running ----------


def run_eval(
    questions: list[Question],
    pdf_dir: Path,
    embedder: Embedder,
    gen_llm: LLM,
    judge_llm: LLM,
    chunk_size: int,
    overlap: int,
    top_k: int,
    on_result: Callable[[int, int, EvalResult], None] | None = None,
) -> list[EvalResult]:
    """Run the pipeline over every question. One collection per source PDF."""
    results: list[EvalResult] = []
    collections: dict[str, Collection] = {}
    try:
        for i, q in enumerate(questions, start=1):
            if q.source_pdf not in collections:
                collections[q.source_pdf] = index_pdf(
                    pdf_dir / q.source_pdf,
                    embedder,
                    chunk_size=chunk_size,
                    overlap=overlap,
                    name=f"eval-{Path(q.source_pdf).stem}",
                )
            answer = ask(q.question, collections[q.source_pdf], embedder, gen_llm, top_k)
            retrieved_pages = [s.chunk.page for s in answer.sources]
            if q.answerable:
                hit: bool | None = any(p in retrieved_pages for p in q.source_pages)
                if answer.abstained:
                    correct: bool | None = False
                else:
                    verdict = judge_llm.complete(
                        build_judge_prompt(q.question, q.expected_answer, answer.text)
                    )
                    correct = parse_verdict(verdict)
            else:
                hit = None
                correct = answer.abstained  # abstaining is the right behaviour
            result = EvalResult(
                question=q,
                answer=answer.text,
                abstained=answer.abstained,
                cited_pages=answer.cited_pages,
                retrieved_pages=retrieved_pages,
                hit=hit,
                correct=correct,
            )
            results.append(result)
            if on_result:
                on_result(i, len(questions), result)
    finally:
        for q in collections:
            store.delete_collection(f"eval-{Path(q).stem}")
    return results


# ---------- metrics ----------


def _rate(flags: list[bool]) -> float | None:
    return round(sum(flags) / len(flags), 4) if flags else None


def compute_metrics(results: list[EvalResult]) -> dict[str, float | int | None]:
    ans = [r for r in results if r.question.answerable]
    unans = [r for r in results if not r.question.answerable]
    judged = [r for r in ans if r.correct is not None]
    return {
        "n_answerable": len(ans),
        "n_unanswerable": len(unans),
        "hit_rate_at_k": _rate([bool(r.hit) for r in ans]),
        "answer_correctness": _rate([bool(r.correct) for r in judged]),
        "judge_failures": len(ans) - len(judged),
        "false_abstain_rate": _rate([r.abstained for r in ans]),
        "citation_accuracy": _rate([any(p in r.question.source_pages for p in r.cited_pages) for r in ans]),
        "correct_abstain_rate": _rate([r.abstained for r in unans]),
    }


