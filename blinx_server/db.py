from __future__ import annotations

import asyncio
import json
import os
from typing import Optional, Dict, Any, Callable

try:
    import asyncpg
except ImportError:
    asyncpg = None

_pool = None


async def get_db_pool(db_url: Optional[str] = None):
    """Returns a shared asyncpg connection pool if DATABASE_URL is configured."""
    global _pool
    if asyncpg is None:
        return None

    url = db_url or os.environ.get("DATABASE_URL")
    if not url:
        return None

    if _pool is None:
        _pool = await asyncpg.create_pool(
            dsn=url,
            min_size=1,
            max_size=4,
            command_timeout=60,
            max_inactive_connection_lifetime=300.0,
            server_settings={
                "tcp_keepalives_idle": "60",
                "tcp_keepalives_interval": "10",
                "tcp_keepalives_count": "5",
            },
        )
    return _pool


async def close_db_pool():
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None


async def claim_next_job(
    worker_id: str,
    worker_pool: Optional[str] = None,
    db_url: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Atomically claims the next pending job from model_jobs using SKIP LOCKED."""
    pool = await get_db_pool(db_url)
    if not pool:
        return None

    query = """
        UPDATE model_jobs
        SET status = 'processing',
            worker_id = $1
        WHERE id = (
            SELECT id
            FROM model_jobs
            WHERE status = 'pending'
              AND ($2::text IS NULL OR worker_pool = $2)
            ORDER BY created_at ASC
            FOR UPDATE SKIP LOCKED
            LIMIT 1
        )
        RETURNING id, mode, task_type, payload, status, tool_call_id, created_at;
    """
    async with pool.acquire() as conn:
        row = await conn.fetchrow(query, worker_id, worker_pool)
        if row:
            job_dict = dict(row)
            if isinstance(job_dict.get("payload"), str):
                try:
                    job_dict["payload"] = json.loads(job_dict["payload"])
                except Exception:
                    pass
            return job_dict
        return None


async def update_job_progress(
    job_id: str,
    progress: int,
    db_url: Optional[str] = None,
) -> None:
    """Updates completion percentage (0-100) in model_jobs."""
    pool = await get_db_pool(db_url)
    if not pool:
        return

    pct = max(0, min(100, int(progress)))
    try:
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE model_jobs SET progress = $1 WHERE id = $2;",
                pct,
                job_id,
            )
    except Exception as e:
        print(f"[DB] Error updating progress for job {job_id}: {e}")


def update_job_progress_threadsafe(
    job_id: str,
    progress: int,
    loop: Optional[asyncio.AbstractEventLoop] = None,
    db_url: Optional[str] = None,
) -> None:
    """Schedules update_job_progress onto the event loop safely from worker threads."""
    if loop is None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
    if loop.is_closed():
        return
    asyncio.run_coroutine_threadsafe(
        update_job_progress(job_id, progress, db_url=db_url),
        loop,
    )


async def complete_job(
    job_id: str,
    result_data: Any = None,
    error_message: Optional[str] = None,
    db_url: Optional[str] = None,
) -> None:
    """Marks a job as completed or error in model_jobs.

    If mode == 'realtime', notifies 'alphadeep_inference_replies' with job_id so
    the waiting serve API request unblocks immediately (event-driven, 0ms polling).
    If linked to a tool_call_id, synchronizes status and metadata back to tool_calls.
    """
    pool = await get_db_pool(db_url)
    if not pool:
        return

    status = "error" if error_message else "completed"
    result_json = json.dumps(result_data) if result_data is not None else None

    async with pool.acquire() as conn:
        async with conn.transaction():
            update_job_sql = """
                UPDATE model_jobs
                SET status = $1,
                    result = $2,
                    error_message = $3,
                    progress = CASE WHEN $1 = 'completed' THEN 100 ELSE progress END
                WHERE id = $4
                RETURNING mode, tool_call_id;
            """
            row = await conn.fetchrow(update_job_sql, status, result_json, error_message, job_id)
            if not row:
                print(f"[DB] Job {job_id} not found in model_jobs.")
                return

            mode = row["mode"]
            tool_call_id = row["tool_call_id"]

            if tool_call_id:
                update_tool_sql = """
                    UPDATE tool_calls
                    SET status = $1,
                        metadata = COALESCE(metadata, '{}'::jsonb) || COALESCE($2::jsonb, '{}'::jsonb),
                        error_message = $3
                    WHERE id = $4;
                """
                await conn.execute(update_tool_sql, status, result_json, error_message, tool_call_id)

            if mode == "realtime":
                await conn.execute("SELECT pg_notify('alphadeep_inference_replies', $1);", str(job_id))

    print(f"[DB] Job {job_id} ({mode}) marked as {status}")


async def update_job_status(
    job_id: str,
    status: str,
    metadata: Optional[Dict[str, Any]] = None,
    error_message: Optional[str] = None,
    db_url: Optional[str] = None,
) -> None:
    """Updates tool_calls row directly if tool_calls table is tracked."""
    pool = await get_db_pool(db_url)
    if not pool:
        return

    try:
        async with pool.acquire() as conn:
            sql = """
                UPDATE tool_calls
                SET status = $1,
                    metadata = $2,
                    error_message = $3
                WHERE id = $4
            """
            await conn.execute(
                sql,
                status,
                json.dumps(metadata) if metadata else None,
                error_message,
                job_id,
            )
            print(f"[DB] Successfully updated tool_calls {job_id} to {status}")
    except Exception as e:
        print(f"[DB] Error updating tool_calls: {e}")


async def listen_for_events(
    channel_handlers: Dict[str, Callable[[str], Any]],
    db_url: Optional[str] = None,
    reconnect_delay: int = 5,
) -> None:
    """Persistent LISTEN loop with automatic reconnection over TCP socket."""
    url = db_url or os.environ.get("DATABASE_URL")
    if not url or asyncpg is None:
        print("[DB Listener] DATABASE_URL not set or asyncpg not installed; listener inactive.")
        return

    while True:
        try:
            print(f"[DB Listener] Connecting to PostgreSQL on {list(channel_handlers.keys())}...")
            conn = await asyncpg.connect(
                url,
                server_settings={
                    "tcp_keepalives_idle": "60",
                    "tcp_keepalives_interval": "10",
                    "tcp_keepalives_count": "5",
                },
            )

            def make_handler(callback):
                def _handler(conn_ref, pid, channel, payload):
                    asyncio.create_task(callback(payload))
                return _handler

            for channel, callback in channel_handlers.items():
                await conn.add_listener(channel, make_handler(callback))
                print(f"[DB Listener] Listening on channel '{channel}'")

            while not conn.is_closed():
                await asyncio.sleep(30)
                await conn.execute("SELECT 1;")

        except asyncio.CancelledError:
            print("[DB Listener] Listener task cancelled.")
            break
        except Exception as e:
            print(f"[DB Listener] Connection dropped: {e}. Reconnecting in {reconnect_delay}s...")
            await asyncio.sleep(reconnect_delay)
