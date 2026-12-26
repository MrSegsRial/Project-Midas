"""A second SQLite file provides an OS-managed writer lease across polls."""

import sqlite3


def lease(root):
    lock = sqlite3.connect(root / "collector.lock", timeout=0, check_same_thread=False)
    try:
        lock.execute("BEGIN EXCLUSIVE")
    except sqlite3.OperationalError as e:
        lock.close()
        raise RuntimeError("Collector busy. Use option 1 to view this cache.") from e
    return lock
