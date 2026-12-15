"""Card 4375bf3b: a failed agent run (is_error) is not a dispatch — it must
return False, carry the run id + error text, and latch the notify debounce
only after MAX_DISPATCH_FAILURES consecutive failures."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tasks_app import agentic_output, agents_platform_client  # noqa: E402
from tasks_app.manager import MAX_DISPATCH_FAILURES  # noqa: E402
from test_agentic_output_debounce import make_manager, make_task  # noqa: E402


def _fire(mgr, task, results, exit_code=1):
    orig_cmd, orig_run = agentic_output.run_command, agents_platform_client.run_agent
    agentic_output.run_command = lambda *a, **k: (exit_code, "out")

    async def fake(**kw):
        return results.pop(0)

    agents_platform_client.run_agent = fake
    try:
        run = {"exit_code": None, "notified": None, "status": None, "output": None,
               "error": None, "session_id": None}
        asyncio.get_event_loop().run_until_complete(mgr._run_agentic_output(task, run))
        return run
    finally:
        agentic_output.run_command, agents_platform_client.run_agent = orig_cmd, orig_run


BAD = {"run_id": "run-bad", "text": "spawn_error: stage=warm_dispatch: x", "is_error": True, "session_id": None}
GOOD = {"run_id": "run-ok", "text": "ok", "is_error": False, "session_id": None}


def test_failed_agent_run_does_not_latch_and_records_run_id_and_text():
    task = make_task()
    mgr, store = make_manager(task)
    run = _fire(mgr, task, [dict(BAD)])
    assert run["status"] == "error"
    assert "run-bad" in run["error"] and "stage=warm_dispatch" in run["error"]
    assert store.notified_codes == []  # not latched: next tick retries


def test_next_tick_retries_after_a_failed_dispatch_then_latches_on_success():
    task = make_task()
    mgr, store = make_manager(task)
    _fire(mgr, task, [dict(BAD)])
    run = _fire(mgr, task, [dict(GOOD)])
    assert run["notified"] is True and run["status"] == "ok"
    assert store.notified_codes == [1]


def test_latches_after_consecutive_failures():
    task = make_task()
    mgr, store = make_manager(task)
    for i in range(MAX_DISPATCH_FAILURES):
        assert store.notified_codes == []
        _fire(mgr, task, [dict(BAD)])
    assert store.notified_codes == [1]
    run = _fire(mgr, task, [])  # debounced: run_agent must not be called
    assert run["notified"] is False and "debounced" in run["output"]


RUNNING = {"run_id": "run-slow", "text": "run ended with status='running'", "is_error": True,
           "status": "running", "session_id": None}


def test_still_running_agent_counts_as_dispatched_and_latches():
    task = make_task()
    mgr, store = make_manager(task)
    _fire(mgr, task, [dict(RUNNING)])
    assert store.notified_codes == [1]  # latched: no second paid run


def test_failure_streak_resets_on_recovery():
    task = make_task()
    mgr, store = make_manager(task)
    for _ in range(2):
        _fire(mgr, task, [dict(BAD)])
    _fire(mgr, task, [], exit_code=0)  # recovered
    _fire(mgr, task, [dict(BAD)])
    assert task["last_notified_exit_code"] is None  # not latched after 1 failure


def test_failure_streak_resets_when_exit_code_changes():
    task = make_task(notify_exit_codes="1,2")
    mgr, store = make_manager(task)
    for _ in range(2):
        _fire(mgr, task, [dict(BAD)], exit_code=1)
    _fire(mgr, task, [dict(BAD)], exit_code=2)
    assert task["last_notified_exit_code"] is None


def test_failed_dispatch_for_new_code_clears_the_old_latch():
    task = make_task(notify_exit_codes="1,2")
    mgr, store = make_manager(task)
    _fire(mgr, task, [dict(GOOD)], exit_code=1)
    assert task["last_notified_exit_code"] == 1
    _fire(mgr, task, [dict(BAD)], exit_code=2)
    assert task["last_notified_exit_code"] is None
    run = _fire(mgr, task, [dict(GOOD)], exit_code=1)
    assert run["notified"] is True  # not debounced by the stale latch


def test_explicit_platform_error_is_preferred_in_run_error():
    task = make_task()
    mgr, _ = make_manager(task)
    res = {**BAD, "text": "", "error": "spawn_error"}
    run = _fire(mgr, task, [res])
    assert "spawn_error" in run["error"]
