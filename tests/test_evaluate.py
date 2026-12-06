import json
import re
from pathlib import Path

import pymupdf
import pytest

from pdfqa.evaluate import (
    CachingLLM,
    DiskCache,
    EvalResult,
    Question,
    Throttle,
    build_judge_prompt,
    compute_metrics,
    load_questions,
    parse_verdict,
    run_eval,
)
from tests.test_retrieve import FakeEmbedder

REPO = Path(__file__).resolve().parents[1]
QUESTIONS = REPO / "eval" / "questions.jsonl"
PDF_DIR = REPO / "eval" / "benchmark_pdfs"


class CountingLLM:
    def __init__(self, reply: str) -> None:
        self.reply, self.calls = reply, 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        return self.reply


def _q(answerable: bool = True, page: int | list[int] | None = 3) -> Question:
    pages = [] if not answerable or page is None else ([page] if isinstance(page, int) else page)
    return Question("q?", "exp", "f.pdf", pages, answerable, "dev")


def _res(q: Question, abstained: bool, cited: list[int], retrieved: list[int], correct: bool | None) -> EvalResult:
    hit = any(p in retrieved for p in q.source_pages) if q.answerable else None
    return EvalResult(q, "a", abstained, cited, retrieved, hit, correct)


# ----- the committed benchmark itself -----


def test_benchmark_questions_are_well_formed() -> None:
    qs = load_questions(QUESTIONS)
    assert 25 <= len(qs) <= 30
    assert any(not q.answerable for q in qs)
    assert {q.split for q in qs} == {"dev", "heldout"}
    assert {q.source_pdf for q in qs} == {p.name for p in PDF_DIR.glob("*.pdf")}
    assert len({q.question for q in qs}) == len(qs)
    assert all(bool(q.source_pages) == q.answerable for q in qs)


def test_ground_truth_evidence_is_on_the_labelled_page() -> None:
    """Guards against wrong page labels: the evidence quote must appear on the primary source page."""
    norm = lambda s: " ".join(s.split())  # noqa: E731
    docs: dict[str, pymupdf.Document] = {}
    for line in QUESTIONS.read_text().splitlines():
        d = json.loads(line)
        if not d["answerable"]:
            continue
        doc = docs.setdefault(d["source_pdf"], pymupdf.Document(PDF_DIR / d["source_pdf"]))
        assert all(1 <= p <= doc.page_count for p in d["source_pages"]), d["question"]
        primary = d["source_pages"][0]
        text = norm(str(doc[primary - 1].get_text()))  # pyright: ignore[reportUnknownMemberType]
        assert norm(d["evidence"]) in text, f"{d['question']!r}: evidence not on p. {primary}"


# ----- judge -----


@pytest.mark.parametrize(
    "reply,expected",
    [("CORRECT", True), ("correct.", True), ("INCORRECT", False), (" Incorrect\n", False), ("**CORRECT**", True), ("maybe", None), ("", None)],
)
def test_parse_verdict(reply: str, expected: bool | None) -> None:
    assert parse_verdict(reply) is expected


def test_judge_prompt_contains_all_parts() -> None:
    p = build_judge_prompt("Q?", "the ref", "the cand")
    assert "Q?" in p and "the ref" in p and "the cand" in p and "INCORRECT" in p


# ----- metrics -----


def test_compute_metrics() -> None:
    a1, a2, a3 = _q(page=1), _q(page=2), _q(page=3)
    u1, u2 = _q(False), _q(False)
    results = [
        _res(a1, False, [1], [1, 9], True),   # hit, correct, cited right page
        _res(a2, False, [7], [2], False),     # hit, wrong answer, cited wrong page
        _res(a3, True, [], [8], False),       # miss, false abstain
        _res(u1, True, [], [4], True),        # correct abstain
        _res(u2, False, [4], [4], False),     # hallucinated answer
    ]
    m = compute_metrics(results)
    assert m["n_answerable"] == 3 and m["n_unanswerable"] == 2
    assert m["hit_rate_at_k"] == round(2 / 3, 4)
    assert m["answer_correctness"] == round(1 / 3, 4)
    assert m["false_abstain_rate"] == round(1 / 3, 4)
    assert m["citation_accuracy"] == round(1 / 3, 4)
    assert m["correct_abstain_rate"] == 0.5


def test_any_acceptable_page_counts_as_hit_and_citation() -> None:
    q = _q(page=[8, 25])  # fact appears on two pages
    m = compute_metrics([_res(q, False, [25], [25, 3], True)])
    assert m["hit_rate_at_k"] == 1.0 and m["citation_accuracy"] == 1.0
    m = compute_metrics([_res(q, False, [3], [3], True)])
    assert m["hit_rate_at_k"] == 0.0 and m["citation_accuracy"] == 0.0


def test_metrics_exclude_judge_failures_and_handle_empty() -> None:
    a = _q(page=1)
    m = compute_metrics([_res(a, False, [1], [1], None)])
    assert m["answer_correctness"] is None and m["judge_failures"] == 1
    assert compute_metrics([])["hit_rate_at_k"] is None


# ----- cache + throttle -----


def test_disk_cache_persists_across_instances(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    DiskCache(path).put("k", "v")
    assert DiskCache(path).get("k") == "v"
    assert DiskCache(path).get("missing") is None


def test_caching_llm_resumes_without_repeating_calls(tmp_path: Path) -> None:
    path = tmp_path / "c.jsonl"
    inner = CountingLLM("answer")
    first = CachingLLM(inner, DiskCache(path), Throttle(6000, sleep=lambda s: None), "gen:m")
    assert first.complete("prompt") == "answer" and inner.calls == 1
    resumed = CachingLLM(inner, DiskCache(path), Throttle(6000, sleep=lambda s: None), "gen:m")
    assert resumed.complete("prompt") == "answer"
    assert inner.calls == 1 and resumed.hits == 1
    other_ns = CachingLLM(inner, DiskCache(path), Throttle(6000, sleep=lambda s: None), "judge:m")
    other_ns.complete("prompt")
    assert inner.calls == 2  # same prompt, different namespace -> not shared


def test_throttle_spaces_calls() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def sleep(s: float) -> None:
        sleeps.append(s)
        now[0] += s

    t = Throttle(rpm=30, clock=lambda: now[0], sleep=sleep)  # 2s apart
    t.wait()  # first call: no wait
    now[0] += 0.5
    t.wait()
    assert sleeps == [pytest.approx(1.5)]


# ----- end to end with fakes -----


def test_run_eval_end_to_end(fixture_pdf: Path, tmp_path: Path) -> None:
    (tmp_path / "fixture.pdf").write_bytes(fixture_pdf.read_bytes())
    qs = [
        Question("cherries?", "cherries", "fixture.pdf", [3], True, "dev"),
        Question("capital of France?", "n/a", "fixture.pdf", [], False, "dev"),
    ]

    class Gen:
        def complete(self, prompt: str) -> str:
            return "Cherries (p. 3)." if "cherries?" in prompt else "I don't know"

    results = run_eval(qs, tmp_path, FakeEmbedder(), Gen(), CountingLLM("CORRECT"), 200, 20, 3)
    assert results[0].hit is True and results[0].correct is True and results[0].cited_pages == [3]
    assert results[1].abstained and results[1].correct is True
    m = compute_metrics(results)
    assert m["hit_rate_at_k"] == 1.0 and m["correct_abstain_rate"] == 1.0


def test_abstaining_on_answerable_skips_judge_and_counts_wrong(fixture_pdf: Path, tmp_path: Path) -> None:
    (tmp_path / "fixture.pdf").write_bytes(fixture_pdf.read_bytes())
    judge = CountingLLM("CORRECT")
    qs = [Question("cherries?", "cherries", "fixture.pdf", [3], True, "dev")]
    [r] = run_eval(qs, tmp_path, FakeEmbedder(), CountingLLM("I don't know"), judge, 200, 20, 3)
    assert r.correct is False and judge.calls == 0
