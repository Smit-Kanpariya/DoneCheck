"""Every test writes paid-call records to its own temporary ledger, never to the real one in ~/.config."""

import pytest

from donecheck import spend


@pytest.fixture(autouse=True)
def spend_ledger(tmp_path, monkeypatch):
    path = tmp_path / "spend.jsonl"
    monkeypatch.setattr(spend, "LEDGER", path)
    return path
