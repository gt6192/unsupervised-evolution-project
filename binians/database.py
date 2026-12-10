from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .__main__ import Binian, Brain, World


class ExperimentDatabase:
    """SQLite persistence for the simulator; one database retains many runs."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA foreign_keys=ON")
        self.connection.executescript("""
        CREATE TABLE IF NOT EXISTS runs (id INTEGER PRIMARY KEY, started_at REAL NOT NULL, stopped_at REAL, status TEXT NOT NULL, seed INTEGER);
        CREATE TABLE IF NOT EXISTS world_state (run_id INTEGER PRIMARY KEY REFERENCES runs(id), updated_at REAL NOT NULL, world_seconds REAL NOT NULL, is_day INTEGER NOT NULL, day_count INTEGER NOT NULL, night_count INTEGER NOT NULL, cycle_count INTEGER NOT NULL, alive_count INTEGER NOT NULL, total_births INTEGER NOT NULL, total_deaths INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS brains (run_id INTEGER NOT NULL REFERENCES runs(id), binian_name TEXT NOT NULL, architecture TEXT NOT NULL, hidden_weights TEXT NOT NULL, hidden_biases TEXT NOT NULL, output_weights TEXT NOT NULL, output_biases TEXT NOT NULL, created_world_seconds REAL NOT NULL, PRIMARY KEY (run_id, binian_name));
        CREATE TABLE IF NOT EXISTS binnians (run_id INTEGER NOT NULL REFERENCES runs(id), name TEXT NOT NULL, generation INTEGER NOT NULL, serial_number INTEGER NOT NULL, born_at REAL NOT NULL, died_at REAL, alive INTEGER NOT NULL, death_cause TEXT, hunger REAL NOT NULL, temperature REAL NOT NULL, mate_appeal REAL NOT NULL, sheltered INTEGER NOT NULL, ate_count INTEGER NOT NULL, cave_seconds REAL NOT NULL, stay_seconds REAL NOT NULL, last_action TEXT NOT NULL, PRIMARY KEY (run_id, name));
        CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id), world_seconds REAL NOT NULL, event_type TEXT NOT NULL, binian_name TEXT, details TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS brain_snapshots (id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id), binian_name TEXT NOT NULL, world_seconds REAL NOT NULL, snapshot_type TEXT NOT NULL, health_points REAL NOT NULL, learning_updates INTEGER NOT NULL, hidden_weights TEXT NOT NULL, hidden_biases TEXT NOT NULL, output_weights TEXT NOT NULL, output_biases TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS generation_brains (run_id INTEGER NOT NULL REFERENCES runs(id), generation INTEGER NOT NULL, binian_name TEXT NOT NULL, snapshot_type TEXT NOT NULL, death_cause TEXT, world_seconds REAL NOT NULL, health_points REAL NOT NULL, learning_updates INTEGER NOT NULL, hidden_weights TEXT NOT NULL, hidden_biases TEXT NOT NULL, output_weights TEXT NOT NULL, output_biases TEXT NOT NULL, PRIMARY KEY (run_id, generation));
        CREATE TABLE IF NOT EXISTS world_control (id INTEGER PRIMARY KEY CHECK (id = 1), status TEXT NOT NULL DEFAULT 'open', closure_note TEXT, closed_at REAL);
        CREATE TABLE IF NOT EXISTS action_history (id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES runs(id), world_seconds REAL NOT NULL, binian_name TEXT NOT NULL, action TEXT NOT NULL);
        CREATE INDEX IF NOT EXISTS idx_events_run_time ON events(run_id, world_seconds);
        CREATE INDEX IF NOT EXISTS idx_snapshots_run_bin ON brain_snapshots(run_id, binian_name, world_seconds);
        CREATE INDEX IF NOT EXISTS idx_actions_run_bin_time ON action_history(run_id, binian_name, world_seconds);
        """)
        self._ensure_column("binnians", "health_points", "REAL NOT NULL DEFAULT 0")
        self._ensure_column("binnians", "learning_updates", "INTEGER NOT NULL DEFAULT 0")
        self._ensure_column("binnians", "first_parent", "TEXT")
        self._ensure_column("binnians", "second_parent", "TEXT")
        self._ensure_column("world_control", "exploration_rate", "REAL")
        self.connection.commit()

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        columns = {row[1] for row in self.connection.execute(f"PRAGMA table_info({table})")}
        if column not in columns:
            self.connection.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def start_run(self, seed: int | None) -> int:
        cursor = self.connection.execute("INSERT INTO runs(started_at, status, seed) VALUES (?, 'running', ?)", (time.time(), seed))
        self.connection.commit()
        return int(cursor.lastrowid)

    def save_brain(self, run_id: int, name: str, brain: Brain, born_at: float) -> None:
        self.connection.execute("INSERT INTO brains VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (run_id, name, "4→6(tanh)→4(linear Q-values)", json.dumps(brain.hidden_weights), json.dumps(brain.hidden_biases), json.dumps(brain.output_weights), json.dumps(brain.output_biases), born_at))

    def save_brain_snapshot(self, run_id: int, binian: Binian, snapshot_type: str, world_seconds: float) -> None:
        self.connection.execute("""INSERT INTO brain_snapshots(run_id, binian_name, world_seconds, snapshot_type, health_points, learning_updates, hidden_weights, hidden_biases, output_weights, output_biases) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""", (run_id, binian.name, world_seconds, snapshot_type, binian.health_points, binian.learning_updates, json.dumps(binian.brain.hidden_weights), json.dumps(binian.brain.hidden_biases), json.dumps(binian.brain.output_weights), json.dumps(binian.brain.output_biases)))

    def save_generation_brain(self, run_id: int, binian: Binian, snapshot_type: str, world_seconds: float, death_cause: str | None = None) -> None:
        """Keep one final representative brain for each Real-world generation.

        An old-age survivor always outranks other deaths. Until one exists, the
        newest terminal/stop record is retained as the generation fallback.
        """
        current = self.connection.execute(
            "SELECT death_cause, health_points FROM generation_brains WHERE run_id=? AND generation=?",
            (run_id, binian.generation),
        ).fetchone()
        is_old_age = death_cause == "old_age"
        if current is not None:
            current_is_old_age = current[0] == "old_age"
            if current_is_old_age and not is_old_age:
                return
            if current_is_old_age and is_old_age and float(current[1]) >= binian.health_points:
                return
        self.connection.execute(
            """INSERT INTO generation_brains(run_id, generation, binian_name, snapshot_type, death_cause, world_seconds, health_points, learning_updates, hidden_weights, hidden_biases, output_weights, output_biases)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(run_id, generation) DO UPDATE SET binian_name=excluded.binian_name, snapshot_type=excluded.snapshot_type, death_cause=excluded.death_cause, world_seconds=excluded.world_seconds, health_points=excluded.health_points, learning_updates=excluded.learning_updates, hidden_weights=excluded.hidden_weights, hidden_biases=excluded.hidden_biases, output_weights=excluded.output_weights, output_biases=excluded.output_biases""",
            (run_id, binian.generation, binian.name, snapshot_type, death_cause, world_seconds, binian.health_points, binian.learning_updates, json.dumps(binian.brain.hidden_weights), json.dumps(binian.brain.hidden_biases), json.dumps(binian.brain.output_weights), json.dumps(binian.brain.output_biases)),
        )

    def record_event(self, run_id: int, world_seconds: float, event_type: str, name: str | None, details: dict) -> None:
        self.connection.execute("INSERT INTO events(run_id, world_seconds, event_type, binian_name, details) VALUES (?, ?, ?, ?, ?)", (run_id, world_seconds, event_type, name, json.dumps(details)))

    def record_action(self, run_id: int, world_seconds: float, name: str, action: str) -> None:
        self.connection.execute("INSERT INTO action_history(run_id, world_seconds, binian_name, action) VALUES (?, ?, ?, ?)", (run_id, world_seconds, name, action))

    def prune_actions(self, run_id: int, keep_from_world_seconds: float) -> None:
        self.connection.execute("DELETE FROM action_history WHERE run_id=? AND world_seconds < ?", (run_id, keep_from_world_seconds))

    def save_state(self, run_id: int, world: World) -> None:
        days, nights, cycles = world.counters()
        self.connection.execute("""INSERT INTO world_state VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_id) DO UPDATE SET updated_at=excluded.updated_at, world_seconds=excluded.world_seconds, is_day=excluded.is_day, day_count=excluded.day_count, night_count=excluded.night_count, cycle_count=excluded.cycle_count, alive_count=excluded.alive_count, total_births=excluded.total_births, total_deaths=excluded.total_deaths""", (run_id, time.time(), world.time_seconds, int(world.is_day()), days, nights, cycles, sum(b.alive for b in world.population), len(world.population), len(world.lifetimes)))
        for b in world.population:
            self.connection.execute("""INSERT INTO binnians(run_id, name, generation, serial_number, born_at, died_at, alive, death_cause, hunger, temperature, mate_appeal, sheltered, ate_count, cave_seconds, stay_seconds, last_action, health_points, learning_updates, first_parent, second_parent) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(run_id, name) DO UPDATE SET died_at=excluded.died_at, alive=excluded.alive, death_cause=excluded.death_cause, hunger=excluded.hunger, temperature=excluded.temperature, mate_appeal=excluded.mate_appeal, sheltered=excluded.sheltered, ate_count=excluded.ate_count, cave_seconds=excluded.cave_seconds, stay_seconds=excluded.stay_seconds, last_action=excluded.last_action, health_points=excluded.health_points, learning_updates=excluded.learning_updates, first_parent=excluded.first_parent, second_parent=excluded.second_parent""", (run_id, b.name, b.generation, b.serial_number, b.born_at, b.died_at, int(b.alive), b.death_cause, b.hunger, b.temperature, b.mate_appeal, int(b.sheltered), b.ate_count, b.cave_seconds, b.stay_seconds, b.last_action, b.health_points, b.learning_updates, b.first_parent, b.second_parent))
        self.connection.commit()

    def stop_run(self, run_id: int) -> None:
        self.connection.execute("UPDATE runs SET status='stopped', stopped_at=? WHERE id=?", (time.time(), run_id))
        self.connection.commit()
        self.connection.close()

    def is_world_closed(self) -> bool:
        row = self.connection.execute("SELECT status FROM world_control WHERE id=1").fetchone()
        return row is not None and row[0] == "closed"

    def request_world_close(self, note: str) -> None:
        self.connection.execute("INSERT INTO world_control(id, status, closure_note, closed_at) VALUES (1, 'closed', ?, ?) ON CONFLICT(id) DO UPDATE SET status='closed', closure_note=excluded.closure_note, closed_at=excluded.closed_at", (note, time.time()))
        self.connection.commit()

    def exploration_rate_override(self) -> float | None:
        row = self.connection.execute("SELECT exploration_rate FROM world_control WHERE id=1").fetchone()
        return None if row is None or row[0] is None else float(row[0])

    def set_exploration_rate(self, rate: float) -> None:
        if not 0 <= rate <= 1:
            raise ValueError("Exploration rate must be between 0 and 1.")
        self.connection.execute("INSERT INTO world_control(id, exploration_rate) VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET exploration_rate=excluded.exploration_rate", (rate,))
        self.connection.commit()
