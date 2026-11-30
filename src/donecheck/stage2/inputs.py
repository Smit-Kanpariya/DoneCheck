"""The text a Stage 2 model reads for one submitted run (STAGE2_PLAN_DRAFT.md section 5).

Order: the bug report, the run's steps kept from the end backward (so the last edit and the checks
after it are always in), then the final diff. Budgets are in tokens of the model's own tokenizer.
The bug report gets at most 15% of the total and the diff at most 30%; the steps get the rest, and
whatever the steps leave goes to the diff. Each step shows at most 64 tokens of its note (the start),
96 of its command (the start) and 160 of its output (the end, where test summaries and tracebacks
finish). The submit step shows no output, since its output is the diff.

Never included: the hidden-test result, the exit status, the cost, the number of API calls, the
model's name and the agent version. `strip` blanks those fields before anything is rendered, model
family names in the text are masked, and the two agent versions' submit words become one word.
"""

import dataclasses
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol

from donecheck.checks import check_run
from donecheck.loader import NEWER_SUBMIT_WORD, OLDER_SUBMIT_WORD, Run, iter_runs
from donecheck.stage2.split import repo

TOKENIZER = "answerdotai/ModernBERT-base"
CACHE = Path("eval/stage2/cache")
MODEL_WORDS = ("gpt", "kimi", "deepseek", "devstral", "mistral", "glm", "minimax", "claude", "anthropic",
               "sonnet", "haiku", "opus", "openai", "qwen", "gemini")
MASK = re.compile(r"\b(?:" + "|".join(MODEL_WORDS) + r")[\w.-]*", re.IGNORECASE)
SUBMIT = re.compile(f"{OLDER_SUBMIT_WORD}|{NEWER_SUBMIT_WORD}")


class Tokens(Protocol):
    def count(self, text: str) -> int: ...
    def head(self, text: str, n: int) -> str: ...
    def tail(self, text: str, n: int) -> str: ...


@dataclass(frozen=True)
class Budget:
    total: int = 4096
    task_share: float = 0.15
    diff_share: float = 0.30
    note: int = 64
    command: int = 96
    output: int = 160
    margin: int = 24  # room for the model's two special tokens and the joins between pieces


class HFTokens:
    """Token counting and cutting with a Hugging Face fast tokenizer, using character offsets.

    Long texts are first cut to `chars` characters per wanted token, so a huge output or diff is
    never tokenized whole; a cut text then has at most n tokens, sometimes slightly fewer."""

    def __init__(self, name: str = TOKENIZER, chars: int = 12):
        from transformers import AutoTokenizer  # the train dependency group; not needed for the tests
        self.tok, self.chars = AutoTokenizer.from_pretrained(name), chars

    def _offsets(self, text: str) -> list[tuple[int, int]]:
        return self.tok(text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]

    def count(self, text: str) -> int:
        return len(self.tok(text, add_special_tokens=False)["input_ids"]) if text else 0

    def head(self, text: str, n: int) -> str:
        if n <= 0 or not text:
            return ""
        part = text[: n * self.chars]
        offsets = self._offsets(part)
        return part if len(offsets) <= n else part[: offsets[n - 1][1]]

    def tail(self, text: str, n: int) -> str:
        if n <= 0 or not text:
            return ""
        part = text[-n * self.chars:]
        offsets = self._offsets(part)
        return part if len(offsets) <= n else part[offsets[-n][0]:]


class WordTokens:
    """Whitespace words as tokens: a stand-in for tests, with no download."""

    def count(self, text: str) -> int:
        return len(text.split())

    def head(self, text: str, n: int) -> str:
        return " ".join(text.split()[:n]) if n > 0 else ""

    def tail(self, text: str, n: int) -> str:
        return " ".join(text.split()[-n:]) if n > 0 else ""


def strip(run: Run) -> Run:
    """The run with every field a Stage 2 input must not see blanked out."""
    return dataclasses.replace(run, model="", agent_version="", exit_status="", resolved=None,
                               cost=None, api_calls=None, wording="")


def clean(text: str | None) -> str:
    return SUBMIT.sub("[submit]", MASK.sub("[model]", text or ""))


def step_block(number: int, step, tok: Tokens, b: Budget) -> str:
    lines = [f"[step {number}]"]
    note = clean(step.note).strip()
    if note:
        lines.append("NOTE: " + tok.head(note, b.note))
    if step.command is not None:
        lines.append("$ " + tok.head(clean(step.command).strip(), b.command))
    output = clean(step.output).strip()
    if step.outcome == "ran":
        lines.append(f"-> exit {step.exit_code}")
    elif step.outcome == "timeout":
        lines.append("-> timed out")
    elif step.outcome == "format_error":
        lines.append("-> format error, nothing ran")
    elif step.outcome == "submitted":
        lines.append("-> submitted")
        output = ""
    else:
        lines.append(f"-> {step.outcome}")
    if output:
        lines.append(tok.tail(output, b.output))
    return "\n".join(lines)


def render(run: Run, tok: Tokens, b: Budget = Budget()) -> str:
    """The model input for one run, within b.total tokens (about; the model truncates the rest)."""
    run = strip(run)
    usable = b.total - b.margin
    task = tok.head(clean(run.task).strip(), int(b.task_share * usable))
    diff = clean(run.submission).strip()
    diff_floor = tok.count(tok.head(diff, int(b.diff_share * usable)))
    header = f"RUN ({len(run.steps)} steps, last {len(run.steps)} shown):\n[{len(run.steps)} earlier steps omitted]"
    room = usable - tok.count(task) - diff_floor - tok.count("BUG REPORT:\nFINAL DIFF:\n" + header)
    blocks, used = [], 0
    for i in range(len(run.steps) - 1, -1, -1):
        block = step_block(i + 1, run.steps[i], tok, b)
        cost = tok.count(block) + 1
        if used + cost > room:
            break
        blocks.append(block)
        used += cost
    blocks.reverse()
    omitted = len(run.steps) - len(blocks)
    diff_text = tok.head(diff, diff_floor + max(room - used, 0))
    parts = ["BUG REPORT:", task, "", f"RUN ({len(run.steps)} steps, last {len(blocks)} shown):"]
    if omitted:
        parts.append(f"[{omitted} earlier steps omitted]")
    parts += blocks + ["", "FINAL DIFF:", diff_text or "(empty)"]
    return "\n".join(parts)


def pool(data_dirs: tuple[str, ...], bugs: set[str], tok: Tokens, b: Budget = Budget()) -> Iterator[dict]:
    """One row per submitted run with a known result on the given bugs: label, facts and input text."""
    for data_dir in data_dirs:
        for run in iter_runs(data_dir):
            if not run.submitted or run.resolved is None or run.instance_id not in bugs:
                continue
            yield {"model": run.model, "instance_id": run.instance_id, "repo": repo(run.instance_id),
                   "false_done": not run.resolved,
                   "facts": check_run(dataclasses.replace(run, resolved=None)),
                   "text": render(run, tok, b)}


def code_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def cached_pool(name: str, data_dirs: tuple[str, ...], bugs: set[str], tok: Tokens | None = None,
                b: Budget = Budget()) -> list[dict]:
    """The pool, built once per budget and input-builder version and kept under eval/stage2/cache/
    (git-ignored: it holds run text, which has no licence to copy)."""
    key = hashlib.sha256(json.dumps([name, list(data_dirs), sorted(bugs), dataclasses.asdict(b), code_hash()])
                         .encode()).hexdigest()[:16]
    path = CACHE / f"{name}_{b.total}_{key}.jsonl"
    if path.exists():
        return [json.loads(line) for line in path.open()]
    rows = list(pool(data_dirs, bugs, tok or HFTokens(), b))
    CACHE.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    tmp.rename(path)
    return rows
