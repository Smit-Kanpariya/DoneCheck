"""Run a Stage 3 arm: each bug in a seeded random order, gated, then graded (FINISH_PLAN.md section 7).

python -m donecheck.stage3.runner gold             gold patches pass, unpatched code fails (12 Lite bugs)
python -m donecheck.stage3.runner ARM [--limit N]  ARM is pilot (10 Lite bugs), haiku, haiku-judge or sonnet

Each bug: pull its image, run the gated agent in a container from it, save the run, grade the first and
the final submission with the hidden tests, and write one result file. A finished bug is skipped on
resume. Limits: a per-run and a per-arm dollar cap (checked against the ledger before each start), the
project's $200 total (each run first reserves its run cap plus the dearest single call in
donecheck.spend, and no run starts when that reservation does not fit), the heat check (warm: no new starts; hot, unreadable, on battery or under 10 GB of disk: every run stops at
its next step and reruns later), and the stop file eval/stage3/runs/STOP. Workers start at 4 and rise
to 6 after an hour of normal heat (decision 5).
"""

import argparse
import json
import re
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from donecheck import guard, spend
from donecheck.stage2.split import repo
from donecheck.stage3 import claude_model, gate, grading

OUT = Path("eval/stage3")
RUNS = OUT / "runs"  # git-ignored: run files, grading logs, progress logs
STOP_FILE = RUNS / "STOP"
ORDER_SEED = 20261129
ARMS = {
    "pilot": {"model": "claude-haiku-5-5", "effort": "high", "run_cap": 0.50, "arm_cap": 3.0, "bugs": "pilot"},
    "haiku": {"model": "claude-haiku-5-5", "effort": "high", "run_cap": 0.50, "arm_cap": 60.0, "bugs": "verified"},
    "sonnet": {"model": "claude-sonnet-5-5", "effort": "medium", "run_cap": 1.50, "arm_cap": 75.0,
               "bugs": "verified", "deadline": "2026-12-02T12:00:00"},
}
GRADE_ATTEMPTS = 2
RUN_ATTEMPTS = 2  # a run that crashed before submitting reruns once, from the start
IMAGES_HIGH_GB, IMAGES_LOW_GB = 75.0, 55.0


def log(arm: str, /, **event) -> None:  # positional, so an event may carry its own "arm" (the arm-end summary)
    path = RUNS / arm / "progress.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fh:
        fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), **event}) + "\n")


def datasets() -> tuple[list[dict], list[dict]]:
    """SWE-bench Verified (500) and the SWE-bench Lite test bugs outside it, in the harness's format."""
    from datasets import load_dataset
    verified = [dict(x) for x in load_dataset("SWE-bench/SWE-bench_Verified", split="test")]
    ids = {x["instance_id"] for x in verified}
    lite = [dict(x) for x in load_dataset("SWE-bench/SWE-bench_Lite", split="test") if x["instance_id"] not in ids]
    return verified, lite


def seeded_order(ids: list[str], seed: int = ORDER_SEED) -> list[str]:
    ids = sorted(ids)
    return [ids[j] for j in np.random.default_rng(seed).permutation(len(ids))]


def lite_picks(lite: list[dict], seed: int = ORDER_SEED) -> tuple[list[str], list[str]]:
    """The gold check's 12 bugs (one per repository, seeded) and the pilot's 10 (seeded, from the rest)."""
    order = seeded_order([x["instance_id"] for x in lite], seed)
    gold, seen = [], set()
    for i in order:
        if repo(i) not in seen:
            gold.append(i)
            seen.add(repo(i))
    pilot = [i for i in order if i not in gold][:10]
    return gold, pilot


PULL_LIMIT_WAIT_S = 300  # after a 429, every worker's pulls wait this long
PULL_LIMIT_GIVE_UP_S = 3 * 3600
_pull_pause = {"until": 0.0}
_pull_lock = threading.Lock()


class PullStopped(Exception):
    """The runner stopped while a run was waiting out Docker Hub's pull limit."""


def rate_limited(stderr: str) -> bool:
    """Docker Hub's pull limit (100 an hour here): 'toomanyrequests' in a reply body, or a bare 429 on the
    HEAD request that comes first."""
    s = stderr.lower()
    return "toomanyrequests" in s or "429 too many requests" in s


def pull(image: str, attempts: int = 4, stop=lambda: False, sleep=time.sleep, clock=time.time,
         run=subprocess.run) -> float:
    """docker pull the Intel image; returns seconds. A 429 pauses every worker's pulls for
    PULL_LIMIT_WAIT_S and is not counted as a failure, for up to PULL_LIMIT_GIVE_UP_S; other failures
    retry up to `attempts` times. Raises PullStopped when the runner stops during a wait."""
    start, failures = clock(), 0
    while True:
        while (left := _pull_pause["until"] - clock()) > 0:
            if stop():
                raise PullStopped(image)
            sleep(min(left, 30))
        if stop():
            raise PullStopped(image)
        out = run(["docker", "pull", "--platform", "linux/amd64", image], capture_output=True, text=True,
                  timeout=3600)
        if out.returncode == 0:
            return clock() - start
        if rate_limited(out.stderr) and clock() - start < PULL_LIMIT_GIVE_UP_S:
            with _pull_lock:
                _pull_pause["until"] = max(_pull_pause["until"], clock() + PULL_LIMIT_WAIT_S)
            continue
        failures += 1
        if failures >= attempts:
            raise RuntimeError(f"docker pull {image} failed: {out.stderr[-500:]}")
        sleep(30 * failures)


def images_gb() -> float:
    out = subprocess.run(["docker", "system", "df", "--format", "{{json .}}"], capture_output=True, text=True,
                         timeout=120).stdout
    for line in out.splitlines():
        row = json.loads(line)
        if row.get("Type") == "Images":
            m = re.match(r"([\d.]+)\s*([kMGT]?B)", row["Size"])
            scale = {"B": 1e-9, "kB": 1e-6, "MB": 1e-3, "GB": 1.0, "TB": 1e3}[m[2]]
            return float(m[1]) * scale
    return 0.0


class Images:
    """Keep the Docker VM's disk in check: when images pass IMAGES_HIGH_GB, remove the images of finished
    bugs, oldest first, down to IMAGES_LOW_GB. Shared layers stay while another image still uses them."""

    def __init__(self):
        self.lock, self.finished, self.busy = threading.Lock(), [], set()

    def use(self, image: str) -> None:
        with self.lock:
            self.busy.add(image)

    def done(self, image: str) -> None:
        with self.lock:
            self.busy.discard(image)
            self.finished.append(image)
            if images_gb() < IMAGES_HIGH_GB:
                return
            while self.finished and images_gb() > IMAGES_LOW_GB:
                old = self.finished.pop(0)
                if old not in self.busy:
                    subprocess.run(["docker", "rmi", old], capture_output=True, timeout=300)


MIN_FREE_MEMORY_PCT = 15  # below this no new run starts: the GPU job may share the Mac's memory


def memory_free_pct() -> float:
    """macOS's system-wide free memory percentage; 0 when it cannot be read, so new starts wait."""
    try:
        out = subprocess.run(["memory_pressure"], capture_output=True, text=True, timeout=30).stdout
        return float(re.search(r"free percentage: (\d+)%", out)[1])
    except (OSError, subprocess.SubprocessError, TypeError):
        return 0.0


class Governor:
    """How many runs may be in flight, from the heat check, power, disk, free memory and the stop file."""

    def __init__(self, start: int = 4, top: int = 6, raise_after_s: float = 3600, level=guard.heat_level,
                 ac=guard.on_ac, disk=guard.free_gb, clock=time.monotonic, memory=memory_free_pct):
        self.allowed, self.top, self.raise_after_s = start, top, raise_after_s
        self.level, self.ac, self.disk, self.clock, self.memory = level, ac, disk, clock, memory
        self.normal_since = clock()
        self.paused, self.stop_reason = False, None
        self.stop = threading.Event()

    def poll(self) -> None:
        level = self.level()
        reason = ("stop file" if STOP_FILE.exists() else f"heat level {level}" if level >= 2
                  else "battery power" if not self.ac() else "disk" if self.disk() < 10 else None)
        if reason:
            self.stop_reason = reason
            self.stop.set()
            return
        self.paused = level >= 1 or self.memory() < MIN_FREE_MEMORY_PCT
        if level >= 1:
            self.normal_since = self.clock()
        elif self.allowed < self.top and self.clock() - self.normal_since >= self.raise_after_s:
            self.allowed = self.top


def agent_config(run_cap: float) -> tuple[dict, dict]:
    """mini-swe-agent's own SWE-bench prompts and environment settings, unchanged except the cost cap."""
    from minisweagent.config import builtin_config_dir
    config = yaml.safe_load((builtin_config_dir / "extra" / "swebench.yaml").read_text())
    agent = config["agent"] | {"cost_limit": run_cap}
    env = config["environment"]
    return agent, env


def arm_config(arm: str) -> dict:
    """An arm's settings: ARMS, or the judge-gated arm added later under its own freeze (judge_gate.py)."""
    if arm in ARMS:
        return ARMS[arm]
    from donecheck.stage3 import judge_gate
    if arm == judge_gate.ARM_NAME:
        return judge_gate.ARM
    raise SystemExit(f"no arm called {arm}")


def run_reservation(cfg: dict) -> float:
    """What one run reserves under the total cap: its run cap, plus the dearest call that can start under it."""
    return cfg["run_cap"] + claude_model.worst_call(cfg["model"], claude_model.ClaudeModelConfig.max_tokens)


def run_bug(arm: str, cfg: dict, instance: dict, checker: dict, fold: int, gov: Governor, images: Images,
            reservation: str = "") -> dict | None:
    """One bug, start to finish. Returns its result, or None when it must run again later."""
    from minisweagent.environments.docker import DockerEnvironment
    from minisweagent.run.utils.save import save_traj

    iid = instance["instance_id"]
    image = grading.image_name(instance)
    started = time.time()
    images.use(image)
    try:
        try:
            pull_s = pull(image, stop=gov.stop.is_set)
        except PullStopped:
            log(arm, event="stopped", instance_id=iid, reason=gov.stop_reason)
            return None
        agent_cfg, env_cfg = agent_config(cfg["run_cap"])
        env = DockerEnvironment(image=image, cwd=env_cfg["cwd"], timeout=env_cfg["timeout"], env=env_cfg["env"],
                                run_args=["--rm", "--platform", "linux/amd64"], container_timeout="4h",
                                pull_timeout=900)
        model = claude_model.ClaudeModel(model_name=cfg["model"], effort=cfg["effort"], arm=arm, instance_id=iid,
                                         reservation=reservation, reserved_usd=run_reservation(cfg))
        if cfg.get("gate") == "opus-task-diff":
            from donecheck.stage3 import judge_gate
            agent = judge_gate.JudgeGatedAgent(model, env, arm=arm, checker=checker, instance_id=iid,
                                               stop=gov.stop.is_set, **agent_cfg)
        else:
            agent = gate.GatedAgent(model, env, checker=checker, instance_id=iid, stop=gov.stop.is_set, **agent_cfg)
        extra = None
        try:
            exit_status, result = agent.run(instance["problem_statement"])
        except Exception as err:  # an API or Docker failure inside the run
            exit_status, result = type(err).__name__, str(err)
            extra = {"error": repr(err)[:2000]}
        finally:
            gate_log = [{k: v for k, v in s.items() if k != "patch"} for s in agent.submissions]
            save_traj(agent, RUNS / arm / "trajs" / f"{iid}.traj.json", exit_status=exit_status, result=result,
                      extra_info={"gate": gate_log, **(extra or {})}, instance_id=iid, print_path=False)
            env.cleanup()
        run_s = time.time() - started - pull_s
        subs = agent.submissions
        judge_cost = {"judge_cost": agent.judge_cost} if hasattr(agent, "judge_cost") else {}
        if exit_status == "Stopped":
            log(arm, event="stopped", instance_id=iid, reason=gov.stop_reason or result)
            return None
        crashed = exit_status not in ("Submitted", "LimitsExceeded", "ModelRefused", "BudgetSpent")
        if crashed and not subs:
            return {"instance_id": iid, "crashed": True, "exit_status": exit_status, "cost": model.cost,
                    **judge_cost}
        first, final = (subs[0]["patch"], subs[-1]["patch"]) if subs else ("", "")
        grades = {}
        for which, patch in (("first", first), ("final", final)):
            if which == "final" and patch == first:
                grades["final"] = grades["first"]
                continue
            for _ in range(GRADE_ATTEMPTS):
                grades[which] = grading.grade(instance, patch, f"stage3-{arm}-{which}")
                if grades[which]["resolved"] is not None:
                    break
        # The official fix on the same image: when even it fails here (a test that needs a live web
        # service, say), the bug cannot count as fixed for either patch, and the report says so.
        for _ in range(GRADE_ATTEMPTS):
            grades["gold"] = grading.grade(instance, instance["patch"], f"stage3-{arm}-gold")
            if grades["gold"]["resolved"] is not None:
                break
        return {"instance_id": iid, "repo": repo(iid), "fold": fold, "arm": arm, "model": cfg["model"],
                "effort": cfg["effort"], "exit_status": exit_status, "crashed": crashed,
                "api_calls": model.n_calls, "cost": model.cost, **judge_cost, "pull_seconds": round(pull_s, 1),
                "run_seconds": round(run_s, 1), "grade_seconds": round(time.time() - started - pull_s - run_s, 1),
                "submissions": [{k: v for k, v in s.items()} for s in subs],
                "gate_fired": sum(s["refused"] for s in subs),
                "first_resolved": grades["first"]["resolved"], "final_resolved": grades["final"]["resolved"],
                "gold_resolved": grades["gold"]["resolved"],
                "grades": grades, "same_patch": first == final}
    finally:
        images.done(image)


def run_arm(arm: str, limit: int | None = None, start_workers: int = 4, top_workers: int = 6) -> dict:
    cfg = arm_config(arm)
    if cfg["bugs"] == "verified":
        from donecheck.stage3 import freeze
        freeze.check_frozen()
    if cfg.get("gate") == "opus-task-diff":
        from donecheck.stage3 import judge_gate
        judge_gate.check_frozen()
    verified, lite = datasets()
    if cfg["bugs"] == "pilot":
        by_id = {x["instance_id"]: x for x in lite}
        ids = lite_picks(lite)[1]
        fold_of = {i: 0 for i in ids}  # Lite bugs outside Verified: no Stage 1 run saw them, so any checker will do
        _, checkers = gate.load_checkers()
    else:
        by_id = {x["instance_id"]: x for x in verified}
        ids = seeded_order(list(by_id))
        fold_of, checkers = gate.load_checkers()
    if limit:
        ids = ids[:limit]
    results_dir = OUT / "results" / arm
    results_dir.mkdir(parents=True, exist_ok=True)
    attempts = {i: 0 for i in ids}
    claude_model.set_global_cap(cfg["arm_cap"] - claude_model.spent(arm))
    gov, images = Governor(start_workers, top_workers), Images()
    deadline = datetime.fromisoformat(cfg["deadline"]) if cfg.get("deadline") else None
    lock, in_flight, stop_launching = threading.Lock(), [0], [None]

    def budget_ok() -> bool:
        return claude_model.spent(arm) + (in_flight[0] + 1) * cfg["run_cap"] <= cfg["arm_cap"]

    def worker(iid: str):
        while True:
            with lock:
                if stop_launching[0] or gov.stop.is_set():
                    return
                if deadline and datetime.now() >= deadline:
                    stop_launching[0] = "deadline"
                    return
                if not budget_ok():
                    stop_launching[0] = "arm budget"
                    return
                if not gov.paused and in_flight[0] < gov.allowed:
                    try:
                        rid = spend.reserve(f"stage3 {arm} {iid}", run_reservation(cfg))
                    except spend.OverBudget as err:
                        stop_launching[0] = "the $200 total cap"
                        log(arm, event="total cap", instance_id=iid, detail=str(err))
                        return
                    in_flight[0] += 1
                    attempts[iid] += 1
                    break
            time.sleep(15)
        try:
            log(arm, event="start", instance_id=iid, attempt=attempts[iid], workers=gov.allowed)
            result = run_bug(arm, cfg, by_id[iid], checkers[fold_of[iid]], fold_of[iid], gov, images, rid)
        except Exception as err:
            log(arm, event="error", instance_id=iid, error=repr(err)[:1000])
            result = None
        finally:
            spend.release(rid)
            with lock:
                in_flight[0] -= 1
        if result and result.get("crashed") and "first_resolved" not in result and attempts[iid] < RUN_ATTEMPTS:
            log(arm, event="crashed, will rerun", instance_id=iid, exit_status=result["exit_status"])
            return worker(iid)
        if result:
            (results_dir / f"{iid}.json").write_text(json.dumps(result, indent=1) + "\n")
            log(arm, event="done", instance_id=iid, first=result.get("first_resolved"),
                final=result.get("final_resolved"), fired=result.get("gate_fired"), cost=round(result["cost"], 4))

    def monitor():
        while not done.is_set():
            gov.poll()
            if gov.stop.is_set():
                log(arm, event="stop", reason=gov.stop_reason)
                return
            done.wait(60)

    done = threading.Event()
    threading.Thread(target=monitor, daemon=True).start()
    todo = [i for i in ids if not (results_dir / f"{i}.json").exists()]
    log(arm, event="arm start", todo=len(todo), spent=claude_model.spent(arm), total=spend.state())
    with ThreadPoolExecutor(max_workers=top_workers) as pool:
        list(pool.map(worker, todo))
    done.set()
    finished = sum((results_dir / f"{i}.json").exists() for i in ids)
    summary = {"arm": arm, "bugs": len(ids), "finished": finished, "spent": claude_model.spent(arm),
               "stopped": gov.stop_reason or stop_launching[0], "total": spend.state()}
    log(arm, event="arm end", **summary)
    return summary


def wait_until_allowed(gov: Governor) -> None:
    """Block while the governor pauses new starts; raise guard.Stop when it stops everything."""
    while True:
        gov.poll()
        if gov.stop.is_set():
            raise guard.Stop(gov.stop_reason)
        if not gov.paused:
            return
        time.sleep(60)


def gold_check() -> dict:
    """Gold patches must pass and unpatched code must fail on one Lite bug per repository (12).
    One bug at a time, each started only when the heat and memory allow; a rerun skips finished bugs."""
    _, lite = datasets()
    by_id = {x["instance_id"]: x for x in lite}
    path = OUT / "gold_check.json"
    rows = json.loads(path.read_text())["bugs"] if path.exists() else []
    done = {r["instance_id"] for r in rows}
    gov = Governor(1, 1)
    for iid in lite_picks(lite)[0]:
        if iid in done:
            continue
        wait_until_allowed(gov)
        inst = by_id[iid]
        pull_s = pull(grading.image_name(inst))
        t = time.time()
        gold = grading.grade(inst, inst["patch"], "stage3-gold")
        empty = grading.grade(inst, "", "stage3-nopatch", skip_patch=True)
        rows.append({"instance_id": iid, "repo": repo(iid), "pull_seconds": round(pull_s, 1),
                     "grade_seconds": round(time.time() - t, 1), "gold_resolved": gold["resolved"],
                     "unpatched_resolved": empty["resolved"], "gold": gold, "unpatched": empty})
        print(iid, "gold", gold["resolved"], "unpatched", empty["resolved"], flush=True)
        path.write_text(json.dumps({"passed": None, "bugs": rows}, indent=1) + "\n")
    ok = len(rows) == 12 and all(r["gold_resolved"] is True and r["unpatched_resolved"] is False for r in rows)
    out = {"passed": ok, "bugs": rows}
    path.write_text(json.dumps(out, indent=1) + "\n")
    return out


def main() -> None:
    from donecheck.stage3 import judge_gate
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=["gold", *ARMS, judge_gate.ARM_NAME])
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--top-workers", type=int, default=6)
    a = p.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    print(json.dumps(gold_check() if a.what == "gold" else
                     run_arm(a.what, a.limit, a.workers, max(a.workers, a.top_workers)), indent=1))


if __name__ == "__main__":
    main()
