"""Project persistence: one SQLite history table per project folder."""
import json
import sqlite3
import time
from pathlib import Path


class ProjectStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        (self.folder / "outputs").mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "project.sqlite")
        self.db.execute("CREATE TABLE IF NOT EXISTS history"
                        "(id INTEGER PRIMARY KEY, created REAL, output TEXT, record TEXT)")

    def add(self, output: str, record: dict) -> int:
        with self.db:
            return self.db.execute("INSERT INTO history(created, output, record) VALUES (?,?,?)",
                                   (time.time(), output, json.dumps(record, default=str))).lastrowid

    def history(self, limit=200) -> list[dict]:
        rows = self.db.execute("SELECT id, created, output, record FROM history ORDER BY id DESC LIMIT ?", (limit,))
        return [{"id": i, "created": c, "output": o, "record": json.loads(r)} for i, c, o, r in rows]
