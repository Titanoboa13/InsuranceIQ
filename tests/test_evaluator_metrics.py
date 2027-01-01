"""Tests for the hallucination, cost and quota-pacing parts of the evaluator.

Offline: the judge model is a stand-in and the clock is fake (CLAUDE.md Section 9).
"""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage

from pipeline import config, evaluator
from pipeline.context_builder import ContextBundle
from pipeline.evaluator import EvalItem, RequestPacer, aggregate, evaluate_item
from pipeline.generator import REFUSAL_MESSAGE, GeneratedAnswer, token_usage
from pipeline.guardrails import DISCLAIMER, apply_output_guardrails
from pipeline.retriever import RetrievedChunk

_ANSWERABLE = EvalItem(1, "factual", "q1", ["Kasko C.10"], False, "2 yıl")
_OFF_TOPIC = EvalItem(2, "out_of_scope", "q2", [], True, REFUSAL_MESSAGE)


def _answer(text: str, refused: bool = False) -> GeneratedAnswer:
    sources = [] if refused else [{"document_type": "Kasko", "article_id": "C.10", "title": ""}]
    return GeneratedAnswer(text, sources, refused, 1, input_tokens=1000, output_tokens=100)


@pytest.fixture
def run(mocker):
    """Evaluate one item with a canned answer and canned judge replies."""

    def _run(item: EvalItem, answer: GeneratedAnswer, *verdicts: str, **kwargs):
        mocker.patch.object(evaluator, "answer_with_guardrails", return_value=answer)
        chunk = RetrievedChunk("Süre iki yıldır.", 0.9, "Kasko", "C.10", "")
        mocker.patch.object(evaluator, "retrieve", return_value=[chunk])
        model = mocker.Mock()
        model.invoke.side_effect = [AIMessage(content=v) for v in verdicts]
        mocker.patch.object(evaluator, "get_generation_model", return_value=model)
        return evaluate_item(item, use_llm_judge=True, **kwargs), model

    return _run


def test_correct_answer_with_an_invented_detail_counts_as_hallucination(run) -> None:
    result, model = run(_ANSWERABLE, _answer("2 yıl, noter şartıyla." + DISCLAIMER), "EVET", "- noter şartı: dayanak yok\nKARAR: HAYIR")

    assert result.answer_correct is True
    assert result.faithful is False
    assert "noter şartı" in result.faithfulness_reasoning
    prompt = model.invoke.call_args.args[0][1].content
    assert "Süre iki yıldır." in prompt  # judged against the retrieved text
    assert DISCLAIMER.strip() not in prompt  # ours, not a claim of the model


def test_off_topic_question_that_gets_answered_is_checked_too(run) -> None:
    result, _ = run(_OFF_TOPIC, _answer("Muz 50 TL."), "HAYIR")

    assert result.refusal_correct is False
    assert result.faithful is False


def test_refusal_is_not_checked(run) -> None:
    result, model = run(_OFF_TOPIC, _answer(REFUSAL_MESSAGE, refused=True))

    assert result.faithful is None
    model.invoke.assert_not_called()


def test_hallucination_rate_covers_judged_answers_only(run) -> None:
    results = [
        run(_ANSWERABLE, _answer("2 yıl."), "EVET", "EVET")[0],
        run(_ANSWERABLE, _answer("5 yıl."), "HAYIR", "HAYIR")[0],
        run(_ANSWERABLE, _answer("2 yıl."), "EVET", "belki")[0],  # no usable verdict
        run(_OFF_TOPIC, _answer(REFUSAL_MESSAGE, refused=True))[0],
    ]

    block = aggregate(results, [_ANSWERABLE] * 3 + [_OFF_TOPIC])

    assert block["overall"]["hallucination_rate"] == pytest.approx(0.5)
    assert block["overall"]["n_answers_checked"] == 2
    assert block["overall"]["n_hallucinated"] == 1
    assert block["cost_proxy"]["faithfulness_judge_calls"] == 3


def test_cost_uses_reported_tokens_and_configured_prices(run, monkeypatch) -> None:
    monkeypatch.setattr(config, "GENERATION_INPUT_PRICE_PER_MTOK", 1.0)
    monkeypatch.setattr(config, "GENERATION_OUTPUT_PRICE_PER_MTOK", 10.0)
    results = [run(_ANSWERABLE, _answer("2 yıl."), "EVET", "EVET")[0]] * 2

    cost = aggregate(results, [_ANSWERABLE] * 2)["cost_proxy"]

    assert (cost["input_tokens"], cost["output_tokens"]) == (2000, 200)
    assert cost["estimated_cost_usd"] == pytest.approx(0.004)
    assert cost["estimated_cost_usd_per_question"] == pytest.approx(0.002)


def test_thinking_tokens_are_billed_as_output() -> None:
    usage = {"input_tokens": 100, "output_tokens": 20, "total_tokens": 170}

    assert token_usage(AIMessage(content="x", usage_metadata=usage)) == (100, 70)
    assert token_usage(AIMessage(content="x")) == (0, 0)


@pytest.mark.parametrize("text", ["Süre 2 yıldır (Kasko C.10).", "(Kasko C.10)"])
def test_guardrails_keep_token_counts(text) -> None:
    answer = _answer(text)
    bundle = ContextBundle("Süre 2 yıldır.", answer.sources, 1)

    checked = apply_output_guardrails(answer, bundle)

    assert (checked.input_tokens, checked.output_tokens) == (1000, 100)


def test_pacer_spaces_requests_evenly(mocker) -> None:
    now = [100.0]
    mocker.patch.object(evaluator.time, "monotonic", side_effect=lambda: now[0])
    sleep = mocker.patch.object(
        evaluator.time, "sleep", side_effect=lambda s: now.__setitem__(0, now[0] + s)
    )
    pacer = RequestPacer(requests_per_minute=12)

    pacer.wait()
    sleep.assert_not_called()
    now[0] += 2
    pacer.wait()
    sleep.assert_called_once_with(pytest.approx(3))
    now[0] += 60
    pacer.wait()
    assert sleep.call_count == 1  # already waited long enough


def test_quota_wait_is_not_counted_as_latency(run, mocker) -> None:
    now = [0.0]
    mocker.patch.object(evaluator.time, "perf_counter", side_effect=lambda: now[0])

    result, _ = run(
        _ANSWERABLE,
        _answer("2 yıl."),
        "EVET",
        "EVET",
        wait_for_quota=lambda: now.__setitem__(0, now[0] + 5),
    )

    assert now[0] == 15  # one wait per LLM request
    assert result.latency_seconds == 0


# --- Splits, repeats and interrupted runs ------------------------------------


def _fake_run(mocker, tmp_path, outcomes: list) -> object:
    """Prepare run_evaluation with two questions; ``outcomes`` are the pipeline's results."""
    mocker.patch.object(evaluator, "RESULTS_DIR", tmp_path)
    mocker.patch.object(
        evaluator, "load_ground_truth",
        return_value=[_ANSWERABLE, replace(_OFF_TOPIC, split="test")],
    )
    mocker.patch.object(evaluator.RequestPacer, "wait")
    mocker.patch.object(evaluator, "load_index")
    mocker.patch.object(evaluator, "CachedEmbeddings")
    mocker.patch.object(evaluator, "answer_with_guardrails", side_effect=outcomes)
    return mocker.patch.object(evaluator, "retrieve", return_value=[])


_RIGHT = GeneratedAnswer("2 yıl", [], False, 1)
_REFUSED = GeneratedAnswer(REFUSAL_MESSAGE, [], True, 0)


def test_repeat_reports_the_question_that_changed(mocker, tmp_path) -> None:
    retrieve = _fake_run(mocker, tmp_path, [_RIGHT, _REFUSED, _REFUSED, _REFUSED])

    block = evaluator.run_evaluation(repeat=2)

    assert block["overall"]["n"] == 4
    assert block["runs"]["unstable_items"] == [1]
    assert [run["answer_accuracy"] for run in block["runs"]["per_run"]] == [1.0, 0.0]
    # The untimed retrieval gives the same result every time, so it is paid for once.
    assert retrieve.call_count == block["cost_proxy"]["raw_retrievals"] == 1


def test_split_selects_its_own_questions(mocker, tmp_path) -> None:
    _fake_run(mocker, tmp_path, [_REFUSED])

    block = evaluator.run_evaluation(split="test")

    assert (block["overall"]["n"], block["overall"]["n_refusal_expected"]) == (1, 1)


def test_interrupted_run_keeps_its_answers_and_is_marked(mocker, tmp_path) -> None:
    _fake_run(mocker, tmp_path, [_RIGHT, RuntimeError("quota")])

    with pytest.raises(RuntimeError, match="quota"):
        evaluator.run_evaluation()

    (path,) = tmp_path.glob("eval_*.json")
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["complete"] is False
    assert [item["id"] for item in report["per_item"]] == [1]


def test_runs_finished_before_an_interruption_get_their_own_report(mocker, tmp_path) -> None:
    _fake_run(mocker, tmp_path, [_RIGHT, _REFUSED, _RIGHT, RuntimeError("quota")])

    with pytest.raises(RuntimeError, match="quota"):
        evaluator.run_evaluation(repeat=3)

    (path,) = [p for p in tmp_path.glob("eval_*.json") if not p.stem.endswith("_partial")]
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["complete"] is True
    assert report["aggregate"]["runs"]["n_runs"] == 1
    assert len(report["per_item"]) == 2


def test_evidence_recall_ignores_line_breaks_and_needs_the_whole_sentence() -> None:
    evidence = {"Kasko A.1": "iki yılda\nzaman aşımına uğrar", "Kasko B.3": "otuz gün içinde"}

    context = "Talepler iki  yılda zaman aşımına uğrar. Otuz gün"

    assert evaluator.compute_evidence_recall(evidence, context) == 0.5
    assert evaluator.compute_evidence_recall({}, context) is None
