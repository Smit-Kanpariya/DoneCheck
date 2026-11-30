"""A mini-swe-agent model class on the official Anthropic SDK (FINISH_PLAN.md section 7).

- mini-swe-agent's first message becomes the top-level system prompt;
- every earlier assistant turn is replayed with its full content blocks, thinking blocks unchanged, so
  the conversation is append-only and its thinking stays valid;
- adaptive thinking at the configured effort, and automatic prompt caching (top-level cache_control);
- no temperature or other sampling parameter is ever sent (Haiku 5.5 rejects the stock config's 0.0);
- each reply is streamed, since a long thinking turn can outlast a plain request; the SDK retries rate
  limits and server errors itself;
- a refusal (stop_reason "refusal") ends the run as ModelRefused;
- every call's token counts, cost and duration go to a JSONL ledger, and mini-swe-agent's global cost
  limit (MSWEA_GLOBAL_COST_LIMIT) backs up the runner's per-arm cap;
- every call's cost also goes to the project's one spend ledger (donecheck.spend, $200 in all). A call
  inside a run spends from the run's reservation (its run cap plus the dearest single call) and ends the
  run as BudgetSpent if that cannot cover the call; a call outside a run reserves its own worst case.

The API key is read from ~/.config/donecheck/anthropic-key (FINISH_PLAN.md decision 8) and never printed
or saved anywhere else.
"""

import json
import os
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from minisweagent.agents.default import TerminatingException
from minisweagent.models import GLOBAL_MODEL_STATS

from donecheck import spend

KEY_FILE = Path.home() / ".config/donecheck/anthropic-key"
LEDGER = Path("eval/stage3/runs/ledger.jsonl")  # git-ignored: it holds the account's rate-limit headers

# Dollars per million tokens: input, 5-minute cache write, cache read, output. Haiku 5.5 charges more
# when the prompt (input plus cache reads and writes) is over 100,000 tokens. From the Claude API
# skill's model table, checked 2026-11-29.
PRICES = {
    "claude-haiku-5-5": [(100_000, (0.10, 0.125, 0.01, 0.50)), (None, (0.50, 0.625, 0.05, 2.50))],
    "claude-sonnet-5-5": [(None, (2.00, 2.50, 0.10, 10.00))],
}
CONTEXT_TOKENS = 1_000_000  # both models' context window (Claude API skill)
_LEDGER_LOCK = threading.Lock()


class ModelRefused(TerminatingException):
    """The model declined to answer (stop_reason "refusal"); the run ends and is counted."""


class BudgetSpent(TerminatingException):
    """The run's reservation under the $200 total cannot cover another call; the run ends and is counted."""


def worst_call(model: str, max_tokens: int) -> float:
    """The most one call can cost: a full context window written to the cache, plus max_tokens of output,
    at the model's dearest price tier."""
    rate_in, rate_write, _, rate_out = PRICES[model][-1][1]
    return (CONTEXT_TOKENS * max(rate_in, rate_write) + max_tokens * rate_out) / 1e6


def read_key(path: Path = KEY_FILE) -> str:
    if not path.is_file():
        raise SystemExit(f"No API key file at {path}. Save one with the command in FINISH_PLAN.md, decision 8.")
    key = path.read_text().strip()
    if not key:
        raise SystemExit(f"{path} is empty")
    return key


def usage_counts(usage: Any) -> dict[str, int]:
    get = (lambda k: usage.get(k)) if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    return {k: int(get(k) or 0) for k in
            ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens", "output_tokens")}


def cost_of(model: str, usage: Any) -> float:
    u = usage_counts(usage)
    prompt = u["input_tokens"] + u["cache_creation_input_tokens"] + u["cache_read_input_tokens"]
    rates = next(r for limit, r in PRICES[model] if limit is None or prompt <= limit)
    return (u["input_tokens"] * rates[0] + u["cache_creation_input_tokens"] * rates[1]
            + u["cache_read_input_tokens"] * rates[2] + u["output_tokens"] * rates[3]) / 1e6


@dataclass
class ClaudeModelConfig:
    model_name: str = "claude-haiku-5-5"
    effort: str = "high"
    max_tokens: int = 64_000
    arm: str = "pilot"
    instance_id: str = ""
    ledger: str = str(LEDGER)
    max_retries: int = 8
    timeout_s: float = 900.0
    model_kwargs: dict = field(default_factory=dict)  # must stay empty: no sampling or other extra parameters
    reservation: str = ""  # the run's reservation in the spend ledger, set by the runner
    reserved_usd: float = 0.0


class ClaudeModel:
    def __init__(self, *, client=None, **kwargs):
        self.config = ClaudeModelConfig(**kwargs)
        if self.config.model_kwargs:
            raise ValueError(f"extra request parameters are not allowed: {sorted(self.config.model_kwargs)}")
        if self.config.model_name not in PRICES:
            raise ValueError(f"no prices for {self.config.model_name}")
        if client is None:
            import anthropic
            client = anthropic.Anthropic(api_key=read_key(), max_retries=self.config.max_retries,
                                         timeout=self.config.timeout_s)
        self.client = client
        self.cost = 0.0
        self.n_calls = 0

    def request(self, messages: list[dict]) -> dict:
        """The exact request body for this conversation."""
        if not messages or messages[0]["role"] != "system":
            raise ValueError("the first message must be the system message")
        body = []
        for m in messages[1:]:
            if m["role"] == "assistant":
                blocks = (m.get("extra") or {}).get("blocks")
                body.append({"role": "assistant", "content": blocks if blocks else m["content"]})
            elif m["role"] == "user":
                body.append({"role": "user", "content": m["content"]})
            else:
                raise ValueError(f"unexpected role {m['role']!r}")
        return {"model": self.config.model_name, "max_tokens": self.config.max_tokens,
                "system": messages[0]["content"], "messages": body,
                "thinking": {"type": "adaptive"}, "output_config": {"effort": self.config.effort},
                "cache_control": {"type": "ephemeral"}}

    def query(self, messages: list[dict], **kwargs) -> dict:
        if kwargs:
            raise ValueError(f"extra request parameters are not allowed: {sorted(kwargs)}")
        req = self.request(messages)
        worst = worst_call(self.config.model_name, self.config.max_tokens)
        who = f"stage3 {self.config.arm} {self.config.instance_id}".strip()
        own = ""
        if not self.config.reservation:
            own = spend.reserve(who, worst)  # a call outside a run reserves for itself
        elif self.cost + worst > self.config.reserved_usd:
            raise BudgetSpent(f"the run's ${self.config.reserved_usd:.2f} reservation cannot cover another call")
        try:
            start = time.time()
            with self.client.messages.stream(**req) as stream:
                msg = stream.get_final_message()
                headers = dict(getattr(getattr(stream, "response", None), "headers", {}) or {})
            seconds = time.time() - start
            cost = cost_of(self.config.model_name, msg.usage)
            spend.record(who, cost, res=self.config.reservation or own, model=self.config.model_name)
        finally:
            if own:
                spend.release(own)
        self.n_calls += 1
        self.cost += cost
        self._ledger(msg, cost, seconds, headers)
        GLOBAL_MODEL_STATS.add(cost)
        if msg.stop_reason == "refusal":
            raise ModelRefused("The model declined to continue (stop_reason refusal).")
        text = "".join(b.text for b in msg.content if b.type == "text")
        blocks = [b.model_dump(exclude_none=True) for b in msg.content]
        return {"content": text,
                "extra": {"blocks": blocks, "stop_reason": msg.stop_reason, "usage": usage_counts(msg.usage),
                          "cost": cost, "seconds": seconds}}

    def _ledger(self, msg, cost: float, seconds: float, headers: dict) -> None:
        entry = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "arm": self.config.arm,
                 "instance_id": self.config.instance_id, "call": self.n_calls, "model": self.config.model_name,
                 "effort": self.config.effort, **usage_counts(msg.usage), "cost_usd": round(cost, 8),
                 "seconds": round(seconds, 2), "stop_reason": msg.stop_reason}
        limits = {k: v for k, v in headers.items() if k.lower().startswith("anthropic-ratelimit")}
        if limits and self.n_calls == 1:
            entry["rate_limits"] = limits
        path = Path(self.config.ledger)
        path.parent.mkdir(parents=True, exist_ok=True)
        with _LEDGER_LOCK, path.open("a") as fh:
            fh.write(json.dumps(entry) + "\n")

    def get_template_vars(self) -> dict[str, Any]:
        return asdict(self.config) | {"n_model_calls": self.n_calls, "model_cost": self.cost}


def spent(arm: str, ledger: str | Path = LEDGER) -> float:
    """Dollars the ledger records for one arm."""
    path = Path(ledger)
    if not path.exists():
        return 0.0
    return sum(e["cost_usd"] for e in map(json.loads, path.open()) if e["arm"] == arm)


def set_global_cap(remaining_usd: float) -> None:
    """mini-swe-agent reads its global cost limit when first imported; set it on the live object too."""
    os.environ["MSWEA_GLOBAL_COST_LIMIT"] = str(remaining_usd)
    GLOBAL_MODEL_STATS.cost_limit = remaining_usd
