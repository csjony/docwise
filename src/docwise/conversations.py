"""Where conversations are kept, so a follow-up question knows what "it" means."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from threading import Lock
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver


class RecentConversations(InMemorySaver):
    """Keeps the latest conversations in this process and forgets the rest.

    LangGraph's own in-memory store never lets go of anything, so a service that runs for weeks
    would hold every question it was ever asked.
    """

    def __init__(self, limit: int = 1000) -> None:
        super().__init__()
        self._limit = limit
        self._order: OrderedDict[str, None] = OrderedDict()
        self._lock = Lock()

    def _touch(self, config: RunnableConfig) -> None:
        thread = config["configurable"]["thread_id"]
        with self._lock:
            self._order[thread] = None
            self._order.move_to_end(thread)
            gone = [self._order.popitem(last=False)[0] for _ in range(len(self._order) - self._limit)]
        for thread in gone:
            self.delete_thread(thread)

    def put(self, config: RunnableConfig, *args: Any, **kwargs: Any) -> RunnableConfig:
        saved = super().put(config, *args, **kwargs)
        self._touch(config)
        return saved

    def put_writes(self, config: RunnableConfig, writes: Sequence[tuple[str, Any]], *args: Any) -> None:
        super().put_writes(config, writes, *args)
        self._touch(config)


def _postgres(database_url: str) -> Any:
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    pool: ConnectionPool[Any] = ConnectionPool(
        database_url,
        min_size=0,
        max_size=5,
        open=True,
        kwargs={"autocommit": True, "prepare_threshold": None, "row_factory": dict_row},
    )
    saver = PostgresSaver(pool)
    saver.setup()
    return saver


def make_checkpointer(database_url: str) -> Any:
    """PostgreSQL when there is a database, so every instance knows every conversation and a
    restart loses none. Without one, this process remembers the recent ones."""
    return _postgres(database_url) if database_url else RecentConversations()


def forget(database_url: str, *, older_than_days: int) -> int:
    """Deletes conversations nobody has continued for a while. Returns how many."""
    saver = _postgres(database_url)
    cutoff = (datetime.now(UTC) - timedelta(days=older_than_days)).isoformat()
    try:
        with saver.conn.connection() as conn:
            rows = conn.execute(
                "SELECT thread_id FROM checkpoints GROUP BY thread_id HAVING max(checkpoint->>'ts') < %s",
                (cutoff,),
            ).fetchall()
        for row in rows:
            saver.delete_thread(row["thread_id"])
        return len(rows)
    finally:
        saver.conn.close()
