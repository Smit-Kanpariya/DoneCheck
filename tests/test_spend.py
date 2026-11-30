"""The one $200 cap: reservations, recorded costs, refusals and reservations left by a dead process."""

import json
import subprocess
import sys

import pytest

from donecheck import spend


def test_reservations_shrink_as_costs_are_recorded_and_end_on_release():
    a = spend.reserve("stage3 pilot a", 10.0)
    assert spend.state()["reserved_usd"] == 10.0 and spend.state()["left_usd"] == 180.0
    spend.record("stage3 pilot a", 4.0, res=a)
    assert spend.state() == {"spent_usd": 4.0, "reserved_usd": 6.0, "cap_usd": 200.0, "margin_usd": 10.0,
                             "left_usd": 180.0}
    spend.record("stage3 pilot a", 7.0, res=a)  # past its reservation: used up, never negative
    assert spend.state()["reserved_usd"] == 0.0 and spend.state()["spent_usd"] == 11.0
    spend.release(a)
    spend.record("judge pilot", 1.5)
    assert spend.state()["left_usd"] == pytest.approx(200 - 10 - 12.5)
    assert spend.by_use(spend.entries()) == {"judge pilot": 1.5, "stage3 pilot": 11.0}


def test_reserve_refuses_what_could_pass_the_cap():
    spend.record("earlier", 150.0)
    with spend.reservation("judge", 30.0):
        with pytest.raises(spend.OverBudget, match="could pass the \\$200 cap"):
            spend.reserve("run", 15.0)  # 150 + 30 + 15 > 190
        spend.reserve("small run", 9.0)
    assert spend.state()["reserved_usd"] == 9.0  # the judge's reservation ended with its block


def test_a_dead_process_reservation_is_released_but_a_batch_reservation_is_kept(spend_ledger):
    pid = int(subprocess.run([sys.executable, "-c", "import os; print(os.getpid())"], capture_output=True,
                             text=True, check=True).stdout)
    batch = spend.reserve("judge final batch", 50.0, process=False)
    with spend_ledger.open("a") as fh:
        fh.write(json.dumps({"kind": "reserve", "id": "crashed", "who": "stage3 haiku x", "usd": 100.0,
                             "pid": pid, "host": spend.socket.gethostname()}) + "\n")
    assert spend.state()["left_usd"] == 40.0
    spend.reserve("stage3 haiku y", 1.0)
    assert spend.state()["reserved_usd"] == 51.0  # the crashed run's $100 came back; the batch still holds $50
    spend.release(batch)
    assert spend.state()["reserved_usd"] == 1.0
