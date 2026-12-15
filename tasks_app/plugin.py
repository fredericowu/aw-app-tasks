"""Entrypoint referenced by aw-app.json's runtime.entrypoint
("tasks_app.plugin:TasksAppPlugin").

Ports the monolith's ``/api/tasks/*`` + the cron-tick loop
(``src/api/task_scheduler.py``) onto the F4 ``ctx`` facades:

* ``ctx.routes`` (``routes:register``) — HTTP sub-app mounted at
  ``/api/apps/tasks`` by the runtime.
* ``ctx.db`` (``db:own-tables``) — tasks + runs live in this app's own
  Postgres tables instead of the monolith's ``.tmp/tasks.json``.
* ``ctx.watchdog`` (``watchdog:tasks``) — replaces the monolith's
  free-running ``asyncio`` while-loop (``TaskScheduler.run``) with a
  periodic tick registered through the gated facade (same pattern
  ``aw-app-git`` uses for its uncommitted-changes watchdog).
* ``ctx.notify`` (``notifications:send``) — run-outcome + agentic_output
  notifications.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time

from . import identity_token as identity_token_mod
from . import routes as routes_mod
from .manager import TaskManager
from .mcp import self_register as mcp_self_register
from .store import TaskStore
from .updates import TaskUpdates

log = logging.getLogger("aw_apps.tasks")

DEFAULT_SCHEDULER_INTERVAL_S = 5.0
MIN_SCHEDULER_INTERVAL_S = 1.0

# identity_token refresh cadence (Kanban design:tasks-app-token-auto-refresh),
# copied from aw-app-agents-platform-runners's own IDENTITY_TOKEN_INTERVAL_S —
# plenty against a 24h-default, half-life refresh policy. See
# identity_token.py's module docstring for the mint+persist design.
IDENTITY_TOKEN_INTERVAL_S = 6.0 * 3600.0


def _scheduler_interval_s(ctx) -> float:
    raw = (ctx.config or {}).get("scheduler_interval_s")
    try:
        interval = float(raw) if raw else DEFAULT_SCHEDULER_INTERVAL_S
    except (TypeError, ValueError):
        interval = DEFAULT_SCHEDULER_INTERVAL_S
    return max(interval, MIN_SCHEDULER_INTERVAL_S)


class TasksAppPlugin:
    def __init__(self) -> None:
        self._notify_shape: dict[str, bool] = {}  # task name -> seeded as a list

    async def activate(self, ctx) -> None:
        self.ctx = ctx
        self.store = TaskStore(ctx)
        self.updates = TaskUpdates(ctx=ctx)
        self.manager = TaskManager(ctx, self.store, self.updates)

        # ATTACH half (aw-workspace src/apps/lifecycle.py) — activate() runs
        # in EVERY worker, which is exactly once per process, which is what a
        # PSUBSCRIBE relay wants. Awaited rather than fired off: the subscribe
        # has to be confirmed before this worker serves requests, or a run
        # that finishes in the gap is delivered nowhere (redis_coord's relay
        # has no replay). Never raises — see start_relay.
        await self.updates.start_relay()

        ctx.routes.register(
            routes_mod.build_routes(ctx, self.store, self.manager, self.updates))

        # Make the MCP endpoint discoverable by aw-mcp-gateway's app-scan.
        # contributes.mcp in the manifest only *declares* the surface — this
        # is what actually serves it. See mcp/self_register.py.
        mcp_self_register.register_self(
            ctx.package_dir, int(os.environ.get("AW_PORT", "9030")),
        )

        if ctx.has("watchdog:tasks"):
            ctx.watchdog.register(
                "scheduler", self._tick, lambda: _scheduler_interval_s(ctx),
                run_immediately=False,
            )
            log.info("aw-app-tasks: scheduler watchdog registered")
            self._register_identity_token_watchdog(ctx)

        log.info("aw-app-tasks activated")

    def _register_identity_token_watchdog(self, ctx) -> None:
        """Register the half-life ``agents_platform_token`` refresh watchdog
        (Kanban ``design:tasks-app-token-auto-refresh``). See
        identity_token.py for the mint+persist design and refresh policy —
        this alone cannot catch a token invalidated before its half-life is
        up (signing-key rotation, owner change, a Postgres cluster restore);
        that half is the refresh-on-401-retry in manager.py's
        ``_dispatch_agent``. Ship both or the card reopens.

        ``run_immediately=True``: ``WatchdogSupervisor.resume()`` (aw-
        workspace core) restarts a ``run_immediately=False`` task's
        sleep-then-tick loop from scratch on every ``RedisLease("core")``
        leadership handoff — the 6h clock would reset to zero on an ordinary
        Redis blip rather than reflecting the token's real age. Same
        reasoning, same fix, as aw-app-agents-platform-runners's identical
        watchdog.
        """
        async def _refresh() -> None:
            try:
                refreshed = await asyncio.to_thread(identity_token_mod.refresh, ctx.config)
            except Exception:  # noqa: BLE001 — a watchdog tick must never raise
                log.warning("identity_token: refresh watchdog tick failed", exc_info=True)
                return
            if refreshed:
                ctx.config["agents_platform_token"] = refreshed
                log.info("identity_token: refreshed agents_platform_token")

        ctx.watchdog.register("identity-token", _refresh, IDENTITY_TOKEN_INTERVAL_S,
                              run_immediately=True)
        log.info("aw-app-tasks: identity-token refresh watchdog registered (every %.0fs)",
                 IDENTITY_TOKEN_INTERVAL_S)

    def register_contributed_task(self, app_id: str, spec: dict) -> bool:
        """Seed one ``contributes.tasks`` declaration. True if it was created.

        This is the provider side of the workspace's task-contribution
        protocol (aw-workspace ``src/apps/tasks.py``): an app declares the
        schedules its features need, and the workspace hands each one here on
        activation.

        **Create-if-absent, matched by name, never updated.** An existing
        task of the same name is left exactly as it is — enabled or not,
        rescheduled or not, command rewritten or not. A schedule is something
        a user tunes, and an app re-asserting its own version on every boot
        would silently undo that. Matching on the name (rather than an id the
        app assigns) also means a task the user already created by hand is
        recognised instead of duplicated.

        Called from the workspace's activation path, which is synchronous and
        already guards against exceptions; raising here is safe but pointless.
        """
        name = str(spec.get("name") or "").strip()
        if not name:
            return False
        # Remember which shape the manifest declares notify_exit_codes in. Core
        # reconcile fingerprints the live value against what it seeded, and
        # the store keeps a string either way, so a list-seeded task and a
        # string-seeded one (e.g. Crispal's "1") can only be told apart here.
        # Core calls this immediately before read_contributed_task, every boot.
        if "notify_exit_codes" in spec:
            self._notify_shape[name] = isinstance(spec["notify_exit_codes"], (list, tuple))
        if any(t.get("name") == name for t in self.store.list()):
            log.info("aw-app-tasks: task %r already exists — leaving it untouched", name)
            return False

        task_type = spec.get("type", "terminal")
        notify = spec.get("notify_exit_codes")
        if isinstance(notify, (list, tuple)):
            notify = ",".join(str(c) for c in notify)
        self.store.create(
            name=name,
            type=task_type,
            cli_type=spec.get("cli_type", "terminal"),
            prompt=spec.get("prompt", "") or "",
            command=spec.get("command"),
            notify_exit_codes=notify,
            schedules=list(spec.get("schedules") or []),
            # Default OFF: a task that starts firing the moment an app is
            # installed is a surprise, and the seeded schedule is a
            # suggestion the user opts into. An app can override, but the
            # quiet default is the right one.
            enabled=bool(spec.get("enabled", False)),
            # type='agent_prompt' routing. Dropped until 2026-08-13, which
            # made an app-contributed agent_prompt task unfireable: the row
            # was created with agent_slug NULL, and _run_agent_prompt has
            # nothing to dispatch to. An app that ships both an agent
            # (contributes.agents) and the schedule driving it has to be able
            # to name that agent here. aw-workspace validates the pair at
            # install time (src/apps/manifest.py), so a slug is present
            # whenever the type is agent_prompt.
            agent_slug=(str(spec.get("agent_slug") or "").strip() or None),
            reuse_session=bool(spec.get("reuse_session", False)),
            # The app's own stable identifier for this task — see
            # validation.normalize_slug for the format, store.SlugConflict
            # for the uniqueness check. Either raising here fails only this
            # one spec: the caller (aw-workspace's TasksRegistry._dispatch)
            # already wraps this whole call per-spec, so a bad/duplicate
            # slug from one app's declaration cannot block another's.
            slug=(str(spec.get("slug") or "").strip() or None),
        )
        log.info("aw-app-tasks: seeded task %r contributed by %s", name, app_id)
        return True

    def read_contributed_task(self, name: str) -> dict | None:
        """One seeded task's current values, for the workspace's reconcile pass.

        Half of the pair that lets an app correct a prompt or command it
        shipped wrong. The workspace decides *what* may change (only fields
        still holding the value it seeded, never ``enabled``/``schedules``);
        this just reports what is live. See aw-workspace
        ``src/apps/seeded_state.py``.
        """
        for task in self.store.list():
            if task.get("name") == name:
                out = dict(task)
                # The store keeps notify_exit_codes as a comma string. Report
                # the list shape only for a task the manifest seeds as a list,
                # so core's fingerprint compare matches it; a string-seeded
                # task is left as stored.
                raw = out.get("notify_exit_codes")
                if self._notify_shape.get(name) and isinstance(raw, str):
                    parts = [p.strip() for p in raw.split(",") if p.strip()]
                    try:
                        out["notify_exit_codes"] = [int(p) for p in parts]
                    except ValueError:
                        pass
                return out
        return None

    def update_contributed_task(self, name: str, changes: dict) -> bool:
        """Apply the workspace's vetted field changes to a seeded task.

        Deliberately dumb: no merge logic and no ownership check here, because
        both already happened on the workspace side and duplicating them is
        how the two copies drift apart. Refuses an unknown name rather than
        creating one — this path exists to correct, never to seed.
        """
        if not changes:
            return False
        target = next((t for t in self.store.list() if t.get("name") == name), None)
        if target is None:
            log.warning("aw-app-tasks: cannot reconcile unknown task %r", name)
            return False
        changes = dict(changes)
        codes = changes.get("notify_exit_codes")
        if isinstance(codes, (list, tuple)):
            changes["notify_exit_codes"] = ",".join(str(c) for c in codes)
        self.store.update(target["id"], changes)
        log.info("aw-app-tasks: reconciled task %r (%s)", name, ", ".join(sorted(changes)))
        return True

    async def deactivate(self) -> None:
        updates = getattr(self, "updates", None)
        if updates is not None:
            await updates.aclose()
        log.info("aw-app-tasks deactivated")

    async def _tick(self) -> None:
        """Scan for due, enabled tasks and fire them — replaces the
        monolith's ``TaskScheduler._tick``. Mirrors its guard: a task
        already mid-run (``manager._firing``) is skipped so a slow run
        doesn't get re-fired every tick until it advances next_fire_at."""
        now = time.time()
        for task in self.store.list():
            if not task.get("enabled"):
                continue
            nf = task.get("next_fire_at")
            if nf is None or now < nf:
                continue
            if self.manager.is_firing(task["id"]):
                continue
            try:
                # start, don't await — a 30-minute agent_prompt run would
                # otherwise block this tick and starve every other schedule.
                # The _firing guard above still prevents a re-fire.
                await self.manager.start_task(task["id"], trigger="cron")
            except Exception:
                log.exception("Task %s: scheduled fire failed", task["id"])
