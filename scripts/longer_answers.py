"""Do cut-off answers explain why GRPO without the format reward samples slightly worse?

    uv run python scripts/longer_answers.py run --model checkpoints/<run_id> --label seed0
    uv run --with scipy python scripts/longer_answers.py compare

``run`` samples 16 answers per test problem at the training limit of 512 tokens, then lets the ones
that were cut off carry on to 2048. The next token depends only on the text so far, so this draws
from the same distribution as sampling with the higher limit from the start, in far less time.
Every answer is scored at each limit. Nothing here changes training, where the limit stays 512.

``compare`` asks how much each model gains from the extra room. If running out of room is what costs
``no-format`` its 0.9 points of pass@1, it should gain about that much more than vanilla GRPO.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from grpo_lab.config import load_config
from grpo_lab.models import autocast, load_policy, resolve_device
from grpo_lab.rollout import generate_group_rollouts
from grpo_lab.tasks import Prompt, Task, build_task
from grpo_lab.train import git_sha, seed_everything

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "evals/longer-answers"
LIMITS = [512, 768, 1024, 1536, 2048]
VANILLA = ["seed0", "seed1", "seed2"]
NO_FORMAT = ["m7-no-format-s0", "m7-no-format-s1", "m7-no-format-s2"]


@torch.no_grad()
def sample_then_continue(
    model: torch.nn.Module,
    task: Task,
    prompts: list[Prompt],
    *,
    n: int,
    batch_size: int,
    limits: list[int],
    temperature: float = 1.0,
    greedy: bool = False,
    amp_dtype: str | None = None,
) -> tuple[list[list[int]], list[bool]]:
    """``n`` answers per prompt, and whether each is still unfinished at the last limit."""
    device = next(model.parameters()).device

    def generate(ids: list[list[int]], group_size: int, max_new_tokens: int):
        with autocast(device, amp_dtype):
            batch = generate_group_rollouts(
                model,
                ids,
                group_size=group_size,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                pad_id=task.pad_id,
                eos_ids=task.eos_ids,
                greedy=greedy,
            )
        return batch.completion_token_lists(), batch.truncated.tolist()

    answers: list[list[int]] = []
    unfinished: list[bool] = []
    per_chunk = max(1, batch_size // n)
    for start in range(0, len(prompts), per_chunk):
        chunk = [p.input_ids for p in prompts[start : start + per_chunk]]
        tokens, cut = generate(chunk, n, limits[0])
        answers += tokens
        unfinished += cut
        print(f"  {min(start + per_chunk, len(prompts))}/{len(prompts)} prompts", flush=True)

    for reached, limit in zip(limits, limits[1:], strict=False):
        todo = [i for i, cut in enumerate(unfinished) if cut]
        print(f"  {len(todo)} unfinished at {reached} tokens", flush=True)
        for start in range(0, len(todo), batch_size):
            rows = todo[start : start + batch_size]
            tokens, cut = generate(
                [prompts[i // n].input_ids + answers[i] for i in rows], 1, limit - reached
            )
            for i, more, still in zip(rows, tokens, cut, strict=True):
                answers[i] = answers[i] + more
                unfinished[i] = still
    return answers, unfinished


def run(args: argparse.Namespace) -> None:
    out = OUT / f"{args.label}.parquet"
    if out.exists():
        raise SystemExit(f"{out} already exists")
    cfg = load_config(
        ROOT / "trainer/configs/gsm8k_grpo.yaml",
        [f"device={args.device}", f"model.name_or_path={args.model}"],
    )
    if cfg.algo.max_new_tokens != LIMITS[0]:
        raise ValueError(f"the training limit is {cfg.algo.max_new_tokens}, not {LIMITS[0]}")
    device = resolve_device(cfg.device)
    seed_everything(args.seed)
    model, tokenizer = load_policy(
        cfg.model.model_copy(update={"gradient_checkpointing": False}), device
    )
    model.eval()
    task = build_task(cfg, tokenizer)
    prompts = task.eval_prompts(args.num_examples)
    torch.manual_seed(args.seed)
    t0 = time.perf_counter()
    answers, unfinished = sample_then_continue(
        model,
        task,
        prompts,
        n=args.samples,
        batch_size=args.batch_size,
        limits=LIMITS,
        temperature=cfg.algo.temperature,
        amp_dtype=cfg.model.amp_dtype,
    )
    repeated = [p for p in prompts for _ in range(args.samples)]
    columns = {
        "id": [p.id for p in repeated],
        "tokens": answers,
        "unfinished": unfinished,
        **{
            f"correct@{k}": task.score(repeated, [a[:k] for a in answers])["correct"]
            for k in LIMITS
        },
    }
    meta = {
        "model": str(args.model),
        "seed": args.seed,
        "samples": args.samples,
        "batch_size": args.batch_size,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else str(device),
        "git_sha": git_sha(),
        "time_s": round(time.perf_counter() - t0),
        "peak_gb": torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else None,
    }
    table = pa.table(columns).replace_schema_metadata({"run": json.dumps(meta)})
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_suffix(".partial")  # so an interrupted write never looks finished
    pq.write_table(table, partial, compression="zstd")
    partial.rename(out)
    print(json.dumps(meta))
    for k in LIMITS:
        print(f"right at {k:>4} tokens: {100 * np.mean(columns[f'correct@{k}']):.2f}%")
    print(f"wrote {out}")


def rates(path: Path) -> dict[str, np.ndarray]:
    """Per limit: the share of answers that are right, and the share still unfinished, in %."""
    d = pq.read_table(path).to_pydict()
    length, cut = np.array([len(t) for t in d["tokens"]]), np.array(d["unfinished"])
    return {
        "right": np.array([100 * np.mean(d[f"correct@{k}"]) for k in LIMITS]),
        "unfinished": np.array(
            [100 * np.mean((length > k) | (cut & (length == k))) for k in LIMITS]
        ),
    }


def compare(args: argparse.Namespace) -> None:
    from scipy import stats

    vanilla, no_format = (
        [rates(OUT / f"{s}.parquet") for s in seeds] for seeds in (VANILLA, NO_FORMAT)
    )

    def row(label: str, a: list[float], b: list[float]) -> dict:
        test = stats.ttest_ind(b, a, equal_var=False)
        low, high = test.confidence_interval()
        diff = float(np.mean(b) - np.mean(a))
        print(
            f"{label:<28} {np.round(a, 2)} {np.round(b, 2)} "
            f"{diff:+.2f} [{low:+.2f}, {high:+.2f}] p={test.pvalue:.3f}"
        )
        return {
            "vanilla": [float(x) for x in a],
            "no_format": [float(x) for x in b],
            "diff": diff,
            "low": float(low),
            "high": float(high),
            "p": float(test.pvalue),
        }

    print("% per seed: vanilla, no-format, then the difference with its Welch 95% CI")
    result = {
        kind: {
            str(k): row(
                f"{kind} at {k}", [r[kind][i] for r in vanilla], [r[kind][i] for r in no_format]
            )
            for i, k in enumerate(LIMITS)
        }
        for kind in ("right", "unfinished")
    }
    result["gain"] = row(  # the question: does no-format gain more from the extra room?
        f"gain, {LIMITS[0]} to {LIMITS[-1]}",
        [r["right"][-1] - r["right"][0] for r in vanilla],
        [r["right"][-1] - r["right"][0] for r in no_format],
    )
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="sample, continue and score one model")
    r.add_argument("--model", required=True, help="checkpoint directory")
    r.add_argument("--label", required=True, help="output name; compare expects the evals/ names")
    r.add_argument("--samples", type=int, default=16)
    r.add_argument("--batch-size", type=int, default=128)
    r.add_argument(
        "--num-examples", type=int, default=10**9, help="first N problems (default: all)"
    )
    r.add_argument("--seed", type=int, default=1, help="not evaluate's 0, so the answers are new")
    r.add_argument("--device", default="cuda", choices=["cuda", "mps", "cpu"])
    c = sub.add_parser("compare", help="vanilla against no-format, three seeds each")
    c.add_argument("--json", type=Path)
    args = parser.parse_args()
    run(args) if args.cmd == "run" else compare(args)


if __name__ == "__main__":
    main()
