"""scripts/longer_answers.py: carrying on a cut-off answer, and scoring it at each limit."""

from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from longer_answers import LIMITS, rates, sample_then_continue

from grpo_lab.rollout import generate_group_rollouts
from grpo_lab.tasks import Prompt


def test_continuing_gives_the_same_answers_as_never_stopping(tiny_model):
    torch.manual_seed(0)
    prompts = [torch.randint(1, 32, (1 + i % 5,)).tolist() for i in range(40)]
    options = dict(group_size=1, temperature=1.0, pad_id=0, greedy=True)
    free = generate_group_rollouts(tiny_model, prompts, max_new_tokens=24, eos_ids=[], **options)
    # Stop on a token that some answers write early, some late and some never.
    rows = [r.tolist() for r in free.completions]
    first = {t: [r.index(t) if t in r else None for r in rows] for t in set(sum(rows, []))}
    eos = next(
        t
        for t, at in sorted(first.items())
        if None in at and any(i is not None and i >= 6 for i in at)
    )
    whole = generate_group_rollouts(
        tiny_model, prompts, max_new_tokens=24, eos_ids=[eos], **options
    )

    answers, unfinished = sample_then_continue(
        tiny_model,
        SimpleNamespace(pad_id=0, eos_ids=[eos]),
        [Prompt(id=str(i), input_ids=p, text="") for i, p in enumerate(prompts)],
        n=1,
        batch_size=16,
        limits=[6, 11, 24],
        greedy=True,
    )
    assert answers == whole.completion_token_lists()
    assert unfinished == whole.truncated.tolist()
    assert 0 < sum(unfinished) < len(prompts)


def test_each_sample_continues_its_own_prompt(tiny_model):
    torch.manual_seed(0)
    prompts = [Prompt(id=str(i), input_ids=[5 + i] * (i + 1), text="") for i in range(3)]
    answers, unfinished = sample_then_continue(
        tiny_model,
        SimpleNamespace(pad_id=0, eos_ids=[9]),
        prompts,
        n=4,
        batch_size=8,
        limits=[3, 8],
    )
    assert len(answers) == len(unfinished) == 12
    for tokens, cut in zip(answers, unfinished, strict=True):
        assert len(tokens) == 8 if cut else tokens[-1] == 9
        assert 9 not in tokens[:-1]


def test_rates_count_an_answer_as_unfinished_until_its_last_token(tmp_path):
    lengths = [100, 512, 513, 2048, 2048]  # the last one never finishes
    table = {
        "tokens": [[1] * k for k in lengths],
        "unfinished": [False, False, False, False, True],
        **{f"correct@{k}": [float(n <= k) for n in lengths] for k in LIMITS},
    }
    pq.write_table(pa.table(table), tmp_path / "a.parquet")
    r = rates(tmp_path / "a.parquet")
    assert r["unfinished"] == pytest.approx([60, 40, 40, 40, 20])
    assert r["right"] == pytest.approx([40, 60, 60, 60, 100])
