"""The Stage 2 bug split: 350 training bugs and 150 test bugs, balanced by repository.

Only bug ids are read, from the run file names; no result, run text or test-model file is opened.
Each repository gives 30% of its bugs to the test set, rounded by largest remainder (ties go to the
repository whose name sorts first), and the test bugs inside a repository are a seeded random draw.
"""

import hashlib
import json
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np

SEED = 20261130
TEST_SHARE = Fraction(3, 10)
SPLIT_PATH = Path("eval/stage2/split.json")
DATA_DIRS = ("data", "data_final")
BUGS = 500


def repo(instance_id: str) -> str:
    """The repository owner part of a SWE-bench id: django__django-13128 gives django."""
    return instance_id.split("__", 1)[0]


def bug_ids(*data_dirs: str | Path) -> list[str]:
    """Every bug id with a run file under the given folders, from the file names alone."""
    ids = set()
    for data_dir in data_dirs:
        for model_dir in Path(data_dir).iterdir():
            if (model_dir / "trajs").is_dir():
                ids.update(p.name.removesuffix(".traj.json") for p in (model_dir / "trajs").glob("*.traj.json"))
    return sorted(ids)


def test_counts(ids: list[str], share: Fraction = TEST_SHARE) -> dict[str, int]:
    """How many test bugs each repository gives: its share, rounded by largest remainder."""
    sizes = Counter(repo(i) for i in ids)
    total = len(ids) * share
    if total.denominator != 1:
        raise ValueError(f"{len(ids)} bugs times {share} is not a whole number")
    exact = {r: n * share for r, n in sizes.items()}
    counts = {r: int(x) for r, x in exact.items()}  # Fraction to int rounds down for positives
    order = sorted(sizes, key=lambda r: (-(exact[r] - counts[r]), r))
    for r in order[: int(total) - sum(counts.values())]:
        counts[r] += 1
    return dict(sorted(counts.items()))


def make_split(ids: list[str], seed: int = SEED) -> dict:
    ids = sorted(set(ids))
    counts = test_counts(ids)
    rng = np.random.default_rng(seed)
    test = []
    for r in counts:  # sorted by repository name; every repository draws, even one that gives 0
        members = sorted(i for i in ids if repo(i) == r)
        test += [members[j] for j in rng.permutation(len(members))[: counts[r]]]
    test = sorted(test)
    train = sorted(set(ids) - set(test))
    return {
        "rule": "30% of each repository's bugs to test, largest-remainder rounding (ties to the first "
                "repository by name), then a numpy default_rng(seed) permutation of each repository's "
                "sorted ids, repositories in name order; the first k are test bugs",
        "seed": seed, "test_share": str(TEST_SHARE),
        "bugs": len(ids), "train_bugs": len(train), "test_bugs": len(test),
        "all_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "test_per_repo": counts,
        "bugs_per_repo": dict(sorted(Counter(repo(i) for i in ids).items())),
        "train": train, "test": test,
    }


def write(split: dict, path: str | Path = SPLIT_PATH) -> str:
    """Write the split and return its sha256. Refuses to change an existing split."""
    path = Path(path)
    text = json.dumps(split, indent=1) + "\n"
    if path.exists() and path.read_text() != text:
        raise SystemExit(f"{path} exists and differs; the split is fixed once written")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def load(path: str | Path = SPLIT_PATH) -> dict:
    split = json.loads(Path(path).read_text())
    if set(split["train"]) & set(split["test"]) or len(split["train"]) + len(split["test"]) != split["bugs"]:
        raise ValueError(f"{path} is not a clean split")
    return split


def main() -> None:
    ids = bug_ids(*DATA_DIRS)
    if len(ids) != BUGS:
        raise SystemExit(f"expected {BUGS} bug ids, found {len(ids)}")
    split = make_split(ids)
    digest = write(split)
    print(f"{SPLIT_PATH}: {split['train_bugs']} training bugs, {split['test_bugs']} test bugs, sha256 {digest}")
    print("test bugs per repository:", split["test_per_repo"])


if __name__ == "__main__":
    main()
