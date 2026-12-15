"""Task execution — ported from the aw monolith's ``src/api/task_manager.py``
(``TaskManager.run_task``) onto the ``ctx`` facades. Three task types are
ported:

* ``terminal``       — writes the prompt into a reusable CLI session, via
                        ``terminal_client.py`` (HTTP against
                        ``config.terminals_api_base``, defaulting to
                        ``http://127.0.0.1:{AW_PORT}`` since the core's own
                        terminals API always lives in the same container —
                        ``config.terminals_api_base`` is left as an explicit
                        override for anyone pointing at a different one).
* ``agentic_output``  — runs a cheap command; on a notable exit code, hands
                        the output to the configured Agents Platform agent
                        to interpret (same delivery mechanism as
                        agent_prompt, ported 1:1 from the monolith's
                        task_manager.py::_run_agentic_output — see that
                        method's own docstring). Requires agent_slug just
                        like agent_prompt does.
* ``agent_prompt``   — calls an Agents Platform agent with the task's prompt,
                        via ``agents_platform_client.py`` against
                        ``config.agents_platform_base``/``agents_platform_token``
                        (same base-URL + bearer-identity-JWT pattern
                        ``aw-app-agents-platform-runners``'s ``mcp_server.py``
                        already uses to reach ``agents-platform-multitenant``
                        from inside this workspace container — the legacy
                        monolith's ``localhost:10005`` in-process reach is
                        not available here). When ``reuse_session`` is set,
                        the returned Agents Platform run's ``session_id`` is
                        persisted onto the task (``ap_session_id``) and sent
                        back as ``session_id`` on the next run, resuming the
                        same conversation.

Session reuse / agent-conversation resume (the monolith's
``ensure_task_session``/``resolve_session_for_task``/agent-session-id
capture-by-polling machinery) is deliberately not reproduced — this app has
no visibility into the core terminal manager's process/session internals,
only the coarse ensure/write HTTP surface described above. `terminal` tasks
here reuse a session purely by id (``task.session_id``), asking the
terminals API whether it's still alive.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time
from functools import partial

from . import agentic_output, agents_platform_client, identity_token, templating, terminal_client
from .store import TaskStore
from .updates import TaskUpdates

logger = logging.getLogger("tasks_app.manager")


def _now() -> float:
    return time.time()


#: Consecutive failed agent dispatches before the notify debounce latches anyway.
MAX_DISPATCH_FAILURES = 3
#: Run statuses meaning "started, not finished" (wait timed out).
_ACTIVE_RUN_STATUSES = ("queued", "pending", "running", "started", "in_progress")


class TaskManager:
    def __init__(self, ctx, store: TaskStore, updates: TaskUpdates | None = None):
        self._ctx = ctx
        self.store = store
        # Pushes run transitions to open Tasks windows on every worker — see
        # updates.py. Optional so a test can build a manager without one; the
        # plugin always supplies the real hub.
        self._updates = updates
        # Guards against a scheduler tick re-firing a task that is still
        # mid-run from a previous tick (mirrors the monolith's
        # TaskScheduler._firing set).
        self._firing: set[str] = set()
        # Consecutive failed agent dispatches per task: a debounce latch is
        # only set for a run that actually started, or after this many
        # failures in a row (so a permanently broken dispatch still stops
        # paying/retrying instead of looping forever).
        self._dispatch_failures: dict[str, tuple[int, int]] = {}  # task -> (exit_code, streak)
        # Strong refs to the detached run bodies started by start_task.
        self._background: set[asyncio.Task] = set()

    def is_firing(self, task_id: str) -> bool:
        return task_id in self._firing

    async def _broadcast_run(self, task_id: str, action: str, run: dict) -> None:
        """Tell every open Tasks window that this task's run just changed
        state. ``action`` is ``"start"`` or ``"finish"``.

        Swallows everything. ``publish`` already does, but this is called from
        ``_finish_task``, which runs detached and folds any exception into a
        "recording the run outcome failed" log line — the one place in this
        app where a broken broadcast would look like a successful run *and*
        skip the notification that follows it.
        """
        if self._updates is None:
            return
        try:
            await self._updates.publish(
                task_id=task_id, action=action, status=run.get("status"),
                run_id=run.get("id"), trigger=run.get("trigger"),
            )
        except Exception:  # noqa: BLE001 — must never fail a real run
            logger.warning("Task %s: could not broadcast the %s update",
                           task_id, action, exc_info=True)

    def _new_run(self, trigger: str, *, params: dict | None = None,
                 env: dict | None = None) -> dict:
        return {
            "id": self.store.next_run_id(),
            "started_at": _now(),
            "trigger": trigger,
            "status": "running",
            "session_id": None,
            "exit_code": None,
            "notified": None,
            "output": None,
            "error": None,
            # Recorded as given (see validation.py) so a run is reproducible
            # from its own row — not a secrets channel, see the same module.
            "params": params or {},
            "env": env or {},
        }

    async def start_task(self, task_id: str, *, trigger: str = "manual",
                         params: dict | None = None, env: dict | None = None) -> dict:
        """Kick a run off and return as soon as it is *started*, with the run
        row already persisted as ``status="running"``.

        This is the path anything time-bounded should use — an HTTP handler,
        or the scheduler tick. Awaiting the whole run instead (``run_task``)
        holds the caller for as long as the work takes, which for an
        ``agent_prompt`` is up to ``agents_platform_client.DEFAULT_TIMEOUT_S``
        (30 minutes). Nothing in front of this workspace keeps a request open
        that long: the tunnel edge cuts at 30s with ``502 workspace
        offline``, the UI reads that as "the task failed", and every retry
        click starts *another* real run behind the dead connection. The
        scheduler had the mirror-image problem — ``_tick`` awaited inline, so
        one slow task starved every other schedule for half an hour.
        """
        task = self.store.get(task_id)
        if not task:
            raise KeyError(task_id)

        run = self._new_run(trigger, params=params, env=env)
        self._firing.add(task_id)
        self.store.insert_run(task_id, run)
        # Not needed for the browser that clicked Run — it reloads on its own
        # — but a SECOND open window or the nav flyout has no other way to
        # learn the run started.
        await self._broadcast_run(task_id, "start", run)
        # Hold a strong reference — asyncio only keeps a weak one, so a
        # fire-and-forget task can otherwise be garbage collected mid-run.
        bg = asyncio.create_task(self._finish_task(task, run))
        self._background.add(bg)
        bg.add_done_callback(self._background.discard)
        return run

    async def run_task(self, task_id: str, *, trigger: str = "manual",
                       params: dict | None = None, env: dict | None = None) -> dict:
        """Run a task to completion and return the finished run. Blocks for
        the full duration — prefer :meth:`start_task` for anything reached
        over HTTP or driven by the scheduler."""
        task = self.store.get(task_id)
        if not task:
            raise KeyError(task_id)

        self._firing.add(task_id)
        try:
            run = self._new_run(trigger, params=params, env=env)
            await self._dispatch(task, run)
            self.store.record_run(task_id, run)
            await self._broadcast_run(task_id, "finish", run)
            await self._maybe_notify(task, run)
            return run
        finally:
            self._firing.discard(task_id)

    async def _finish_task(self, task: dict, run: dict) -> None:
        """Body of a run started by :meth:`start_task` — dispatch, settle the
        row, notify. Runs detached, so it must never raise."""
        task_id = task["id"]
        try:
            await self._dispatch(task, run)
            self.store.finish_run(task_id, run)
            # THE fix for "status stuck on running": until now this path
            # settled the row in Postgres and sent a toast, and the window
            # itself was never told (card 3d65bf3b-9510-8171-b5ce-eb05624b7bb7).
            await self._broadcast_run(task_id, "finish", run)
            await self._maybe_notify(task, run)
        except Exception:  # noqa: BLE001 - detached: nothing would surface it
            logger.exception("Task %s: recording the run outcome failed", task_id)
        finally:
            self._firing.discard(task_id)

    async def _dispatch(self, task: dict, run: dict) -> None:
        """Run the task body for its type, folding any failure into the run
        dict — a task run must never crash the scheduler."""
        task_id = task["id"]
        task_type = task.get("type") or "terminal"
        try:
            if task_type == "terminal":
                await self._run_terminal(task, run)
            elif task_type == "agentic_output":
                await self._run_agentic_output(task, run)
            elif task_type == "agent_prompt":
                await self._run_agent_prompt(task, run)
            else:
                run["status"] = "error"
                run["error"] = f"unknown task type {task_type!r}"
        except Exception as e:  # noqa: BLE001
            logger.exception("Task %s run failed: %s", task_id, e)
            run["status"] = "error"
            run["error"] = str(e)

    async def _maybe_notify(self, task: dict, run: dict) -> None:
        if self._ctx.has("notifications:send") and (
            run.get("trigger") != "cron" or run["status"] != "ok"
        ):
            await self._notify_run_outcome(task, run)

    # ------------------------------------------------------------------
    # terminal
    # ------------------------------------------------------------------

    async def _run_terminal(self, task: dict, run: dict) -> None:
        base = (self._ctx.config or {}).get("terminals_api_base") or (
            f"http://127.0.0.1:{os.environ.get('AW_PORT', '9030')}"
        )

        prompt = (task.get("prompt") or "").rstrip()
        prompt, err = templating.render(prompt, run.get("params") or {})
        if err:
            run["status"] = "error"
            run["error"] = err
            return
        session_name = f"Task: {task['name']}"
        # cli_type "terminal" means a plain login shell, NOT a command called
        # "terminal" — core would run `bash -lc "cd …; terminal"` and the PTY
        # would die on command-not-found before the prompt ever landed.
        cli_type = (task.get("cli_type") or "terminal").strip()
        cmd = None if cli_type in ("", "terminal") else cli_type
        sid = await terminal_client.ensure_session(
            base, name=session_name, command=cmd, session_id=task.get("session_id"),
        )
        if sid != task.get("session_id"):
            self.store.set_session_id(task["id"], sid)
        run["session_id"] = sid

        if prompt:
            await terminal_client.write_prompt(base, sid, prompt)
        run["status"] = "ok"

    # ------------------------------------------------------------------
    # agentic_output
    # ------------------------------------------------------------------

    async def _run_agentic_output(self, task: dict, run: dict) -> None:
        """Run the task's command (cheap, no LLM); only if the exit code is
        *notable* (see notify_exit_codes) hand the command's output + the
        task's prompt to the configured Agents Platform agent to interpret
        and act — this is the point of the type: pay for an agent
        invocation only when something actually changed, not on every tick.

        Ported 1:1 from the monolith's task_manager.py::_run_agentic_output
        — it reuses the exact same delivery mechanism as agent_prompt
        (agents_platform_client.run_agent), so notifications actually reach
        wherever the picked agent_slug delivers to (e.g. a telegram-* agent
        replies into the user's Telegram chat) instead of only the
        workspace SPA's in-app notification tray.
        """
        raw_command = (task.get("command") or "").strip()
        if not raw_command:
            run["status"] = "error"
            run["error"] = "agentic_output task has no command configured"
            return
        slug = (task.get("agent_slug") or "").strip()
        if not slug:
            run["status"] = "error"
            run["error"] = "agentic_output task has no agent_slug configured"
            return

        params = run.get("params") or {}
        # shell_quote=True: this command is about to run via
        # subprocess.run(..., shell=True) — a param value is caller-supplied
        # and MUST be shell-escaped before splicing it in, or any caller of
        # run_task can break out of the command via `;`, `|`, `$()`, etc.
        # (CWE-78). The prompt below goes to an LLM agent, not a shell —
        # left unquoted on purpose, see templating.render's own docstring.
        command, err = templating.render(raw_command, params, shell_quote=True)
        if err:
            run["status"] = "error"
            run["error"] = f"command: {err}"
            return
        base_prompt, err = templating.render((task.get("prompt") or "").strip(), params)
        if err:
            run["status"] = "error"
            run["error"] = f"prompt: {err}"
            return

        notify_codes = agentic_output.parse_notify_codes(task.get("notify_exit_codes"))
        loop = asyncio.get_event_loop()
        exit_code, output = await loop.run_in_executor(
            None, partial(agentic_output.run_command, command, env=run.get("env") or None),
        )
        run["exit_code"] = exit_code

        notify = agentic_output.should_notify(exit_code, notify_codes)
        run["notified"] = notify
        last_notified_exit_code = task.get("last_notified_exit_code")
        if not notify:
            # Recovered (or never notable) — re-arm so the next time it goes
            # notable is treated as a fresh occurrence, not a continuation.
            if last_notified_exit_code is not None:
                self.store.set_last_notified_exit_code(task["id"], None)
            self._dispatch_failures.pop(task["id"], None)  # recovered: streak over
            run["status"] = "ok"
            run["output"] = f"exit={exit_code} — no notable difference, agent not invoked"
            return

        if last_notified_exit_code == exit_code:
            # Same notable exit code as the last run that already paid for an
            # agent invocation — the underlying condition hasn't changed, it's
            # just still broken. Notifying again on every tick while it stays
            # stuck is what turned one real failure into 58 paid runs over
            # 27.5h (2026-08-18/20, ~$20). Stay quiet until it changes.
            run["notified"] = False
            run["status"] = "ok"
            run["output"] = (
                f"exit={exit_code} — still notable but unchanged since the last "
                "run that notified the agent; agent not invoked (debounced "
                "until the exit code changes)"
            )
            return

        combined_prompt = (
            f"{base_prompt}\n\nSaída do comando (exit code {exit_code}):\n"
            f"{agentic_output.truncate(output)}"
        ).strip()

        if last_notified_exit_code is not None:
            # A different notable code than the last latched one: that latch
            # no longer describes the current condition, whatever this
            # dispatch's outcome (else a failed dispatch leaves it stale).
            self.store.set_last_notified_exit_code(task["id"], None)
        dispatched = await self._dispatch_agent(task, run, prompt=combined_prompt)
        if dispatched:
            # The agent was actually invoked (and paid for) for this exit code —
            # debounce it until the condition changes.
            self._dispatch_failures.pop(task["id"], None)
            self.store.set_last_notified_exit_code(task["id"], exit_code)
        else:
            # The agent never ran (spawn_error, auth, config). Latching now
            # would silence the alert for a triage nobody did; retry on the
            # next tick and latch only after repeated failures.
            prev_code, prev_n = self._dispatch_failures.get(task["id"], (exit_code, 0))
            fails = (prev_n if prev_code == exit_code else 0) + 1
            self._dispatch_failures[task["id"]] = (exit_code, fails)
            if fails >= MAX_DISPATCH_FAILURES:
                self._dispatch_failures.pop(task["id"], None)
                self.store.set_last_notified_exit_code(task["id"], exit_code)

    # ------------------------------------------------------------------
    # agent_prompt
    # ------------------------------------------------------------------

    async def _run_agent_prompt(self, task: dict, run: dict) -> None:
        prompt = (task.get("prompt") or "").strip()
        if not prompt:
            run["status"] = "error"
            run["error"] = "agent_prompt task has no prompt configured"
            return

        prompt, err = templating.render(prompt, run.get("params") or {})
        if err:
            run["status"] = "error"
            run["error"] = err
            return

        await self._dispatch_agent(task, run, prompt=prompt)

    # ------------------------------------------------------------------
    # shared agents-platform dispatch (agentic_output + agent_prompt)
    # ------------------------------------------------------------------

    async def _dispatch_agent(self, task: dict, run: dict, *, prompt: str) -> bool:
        """Call agents-platform-multitenant for either task type, settle
        ``run``, and persist session reuse. On an ``AgentsPlatformUnauthorized``
        (HTTP 401 — the configured token was rejected, not necessarily due
        yet by half-life: a signing-key rotation, an owner change, or a
        Postgres cluster restore can all invalidate it early) force-refresh
        the token via ``identity_token.refresh`` and retry exactly once.

        Returns True once agents-platform-multitenant actually answered the
        run request (whether or not the run itself succeeded) — False for a
        pre-flight validation failure or a transport error that survived the
        retry. Callers use this to gate a dispatch-specific side effect
        (agentic_output's debounce marker) — matches this method's
        pre-unification behaviour, where only a completed HTTP round trip
        counted.
        """
        cfg = self._ctx.config or {}
        base = cfg.get("agents_platform_base")
        token = cfg.get("agents_platform_token")
        if not base or not token:
            run["status"] = "error"
            run["error"] = (
                f"{task.get('type')} task needs config.agents_platform_base and "
                "config.agents_platform_token set — see aw-app.json config_schema"
            )
            return False

        slug = (task.get("agent_slug") or "").strip()
        if not slug:
            run["status"] = "error"
            run["error"] = f"{task.get('type')} task has no agent_slug configured"
            return False

        reuse = bool(task.get("reuse_session"))
        prior_session = task.get("ap_session_id") if reuse else None
        target_slug = cfg.get("agents_platform_target") or "adhoc"

        try:
            result = await agents_platform_client.run_agent(
                base=base, token=token, slug=slug, prompt=prompt,
                target_slug=target_slug, session_id=prior_session,
            )
        except agents_platform_client.AgentsPlatformUnauthorized:
            # refresh() is sync httpx inside this async app — wrap in
            # asyncio.to_thread so it doesn't block the event loop that also
            # serves the rest of the workspace.
            refreshed = await asyncio.to_thread(identity_token.refresh, cfg, force=True)
            if not refreshed:
                run["status"] = "error"
                run["error"] = "agents-platform rejected the token (401) and refresh failed"
                return False
            self._ctx.config["agents_platform_token"] = refreshed
            try:
                result = await agents_platform_client.run_agent(
                    base=base, token=refreshed, slug=slug, prompt=prompt,
                    target_slug=target_slug, session_id=prior_session,
                )
            except agents_platform_client.AgentsPlatformError as e:
                run["status"] = "error"
                run["error"] = str(e)
                return False
        except agents_platform_client.AgentsPlatformError as e:
            run["status"] = "error"
            run["error"] = str(e)
            return False

        run["session_id"] = result.get("run_id")
        run["output"] = result.get("text")
        if result.get("is_error"):
            run["status"] = "error"
            run["error"] = (
                f"agent run {result.get('run_id') or '?'} failed: "
                f"{result.get('error') or result.get('text') or 'agents-platform run failed (no message)'}"
            )
        else:
            run["status"] = "ok"

        if reuse and result.get("session_id"):
            try:
                self.store.set_ap_session_id(task["id"], result["session_id"])
            except Exception:
                logger.warning("Task %s: could not persist ap_session_id", task["id"])
        # The wait timed out on a run that is still going: it WAS dispatched
        # (and may still act) — a second paid run for it would duplicate it.
        return run["status"] == "ok" or result.get("status") in _ACTIVE_RUN_STATUSES

    # ------------------------------------------------------------------
    # notifications
    # ------------------------------------------------------------------

    async def _notify_run_outcome(self, task: dict, run: dict) -> None:
        name = task.get("name") or task["id"]
        if run["status"] == "ok":
            message = f"{name} ran successfully ({run['trigger']})"
            level = "success"
        else:
            message = f"{name} failed: {run.get('error') or 'unknown error'}"
            level = "error"
        await self._safe_notify(message, level=level, title=f"Task {name}")

    async def _safe_notify(self, message: str, *, level: str, title: str) -> None:
        try:
            result = self._ctx.notify(message, level=level, title=title)
            if result is not None and hasattr(result, "__await__"):
                await result
        except Exception:
            logger.exception("notify failed")
