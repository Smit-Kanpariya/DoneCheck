"""One cap on every paid Claude API call DoneCheck makes: $200 in all (FINISH_PLAN.md section 3).

python -m donecheck.spend      prints what is spent, reserved and left, and the spend by use

Every paid call, from any stage and any worktree, is written to one ledger outside the repository,
~/.config/donecheck/spend.jsonl, next to the API key. Work that can spend money first reserves the most
it could cost: a Stage 3 run reserves its run cap plus the dearest single call, and a judge call or batch
reserves every request at its longest. `reserve` refuses when what is spent, plus what is still
reserved, plus the new reservation would pass the cap less a margin. Each cost recorded against a
reservation shrinks it by the same amount, and `release` ends it when the work is over. A reservation
whose process has gone (a crash or a kill) is released by the next `reserve`; a batch's reservation
outlives the process that sent it and ends when the batch is collected.

The ledger prices each reply from its token counts. The margin is for what it cannot see, such as a
request that fails part-way and is still billed. The hard backstop is the account itself: prepaid
credits with automatic reload turned off cannot be overspent.
"""

import fcntl
import json
import os
import socket
import time
import uuid
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path

CAP_USD = 200.0
MARGIN_USD = 10.0
LEDGER = Path(os.environ.get("DONECHECK_SPEND_LEDGER", str(Path.home() / ".config/donecheck/spend.jsonl")))


class OverBudget(RuntimeError):
    """The new work could take the total past the cap."""


def tally(entries) -> dict:
    spent, reserved, used, released = 0.0, {}, {}, set()
    for e in entries:
        if e["kind"] == "spend":
            spent += e["usd"]
            if e.get("res"):
                used[e["res"]] = used.get(e["res"], 0.0) + e["usd"]
        elif e["kind"] == "reserve":
            reserved[e["id"]] = e["usd"]
        elif e["kind"] == "release":
            released.add(e["id"])
    outstanding = sum(max(0.0, usd - used.get(i, 0.0)) for i, usd in reserved.items() if i not in released)
    return {"spent_usd": round(spent, 6), "reserved_usd": round(outstanding, 6), "cap_usd": CAP_USD,
            "margin_usd": MARGIN_USD, "left_usd": round(CAP_USD - MARGIN_USD - spent - outstanding, 6)}


def by_use(entries) -> dict[str, float]:
    """Dollars spent per use: the first two words of each entry's `who` (such as "stage3 haiku")."""
    out: dict[str, float] = defaultdict(float)
    for e in entries:
        if e["kind"] == "spend":
            out[" ".join(e["who"].split()[:2])] += e["usd"]
    return {k: round(v, 4) for k, v in sorted(out.items())}


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@contextmanager
def _locked():
    """The ledger, open for reading and appending, under an exclusive lock across processes."""
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a+", encoding="utf-8") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield fh
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _entries(fh) -> list[dict]:
    fh.seek(0)
    return [json.loads(line) for line in fh if line.strip()]


def _append(fh, entry: dict) -> None:
    fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **entry}) + "\n")
    fh.flush()


def entries() -> list[dict]:
    with _locked() as fh:
        return _entries(fh)


def state() -> dict:
    return tally(entries())


def reserve(who: str, usd: float, process: bool = True) -> str:
    """Reserve up to `usd` for one piece of work; refuses with OverBudget when it might not fit.

    A reservation belongs to the calling process, and the next `reserve` releases it once that process
    has gone. Pass process=False for one that must outlive it (a batch, released when collected)."""
    host = socket.gethostname()
    with _locked() as fh:
        seen = _entries(fh)
        ended = {e["id"] for e in seen if e["kind"] == "release"}
        for e in seen:
            if (e["kind"] == "reserve" and e["id"] not in ended and e.get("pid") and e.get("host") == host
                    and not _alive(e["pid"])):
                gone = {"kind": "release", "id": e["id"], "why": "its process has gone"}
                _append(fh, gone)
                seen.append(gone)
        now = tally(seen)
        if usd > now["left_usd"]:
            raise OverBudget(f"{who}: up to ${usd:.2f} could pass the ${CAP_USD:.0f} cap (spent "
                             f"${now['spent_usd']:.2f}, reserved ${now['reserved_usd']:.2f}, "
                             f"${now['left_usd']:.2f} left after the ${MARGIN_USD:.0f} margin)")
        rid = uuid.uuid4().hex[:12]
        entry = {"kind": "reserve", "id": rid, "who": who, "usd": usd}
        if process:
            entry |= {"pid": os.getpid(), "host": host}
        _append(fh, entry)
        return rid


def record(who: str, usd: float, res: str = "", **info) -> None:
    """Write one paid call's cost (already spent, so this never refuses)."""
    with _locked() as fh:
        _append(fh, {"kind": "spend", "who": who, "usd": usd, "res": res, **info})


def release(rid: str) -> None:
    with _locked() as fh:
        _append(fh, {"kind": "release", "id": rid})


@contextmanager
def reservation(who: str, usd: float):
    rid = reserve(who, usd)
    try:
        yield rid
    finally:
        release(rid)


if __name__ == "__main__":
    seen = entries()
    print(json.dumps(tally(seen) | {"spent_by_use_usd": by_use(seen), "ledger": str(LEDGER)}, indent=1))
