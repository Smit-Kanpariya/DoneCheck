"""Grade a patch with the SWE-bench harness on this Mac (FINISH_PLAN.md section 7, Grading).

The harness (swebench 5.0.2) runs the bug's hidden tests in a container from the bug's own image, the
same image the agent used. Images are the published Intel (x86_64) ones; Colima runs them through
Rosetta. The harness's logs go under eval/stage3/runs/grading/ (git-ignored).
"""

from pathlib import Path

import swebench.harness.run_evaluation as harness
from swebench.harness.constants import APPLY_PATCH_FAIL, LOG_INSTANCE
from swebench.harness.utils import make_test_spec

LOGS = Path("eval/stage3/runs/grading")
harness.RUN_EVALUATION_LOG_DIR = LOGS
TIMEOUT_S = 1800


def docker_client():
    return harness._docker_client()


def image_name(instance: dict) -> str:
    """The published image, as mini-swe-agent names it (docker.io prefix, lower case)."""
    return f"docker.io/{instance['image']}".lower()


def grade(instance: dict, patch: str, run_id: str, client=None, skip_patch: bool = False,
          timeout: int = TIMEOUT_S) -> dict:
    """{"resolved": True/False/None, "applied": ..., "error": text or None}. None means the harness
    itself failed (an infrastructure problem, not a verdict on the patch); the runner retries once."""
    iid = instance["instance_id"]
    if not skip_patch and not (patch or "").strip():
        return {"resolved": False, "applied": False, "error": None, "empty": True}
    pred = {"instance_id": iid, "model_name_or_path": run_id, "model_patch": patch or ""}
    out = harness.run_instance(make_test_spec(instance), pred, client or docker_client(), run_id,
                               timeout=timeout, skip_patch=skip_patch)
    if out:
        report = out[1][iid]
        return {"resolved": bool(report["resolved"]), "applied": report.get("patch_successfully_applied"),
                "error": None}
    log = LOGS / run_id / run_id.replace("/", "__") / iid / LOG_INSTANCE
    text = log.read_text(errors="replace") if log.exists() else ""
    if APPLY_PATCH_FAIL in text:
        return {"resolved": False, "applied": False, "error": None}
    if "Test timed out" in text:
        return {"resolved": False, "applied": True, "error": None, "tests_timed_out": True}
    return {"resolved": None, "applied": None, "error": text[-2000:] or "the harness returned nothing"}
