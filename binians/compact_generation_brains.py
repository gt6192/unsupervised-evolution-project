"""Compact legacy Real-world brain records to one representative per generation."""

from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path


def compact(database: Path, source_database: Path | None = None) -> tuple[int, int, int]:
    connection = sqlite3.connect(database)
    connection.row_factory = sqlite3.Row
    source = connection
    if source_database is not None:
        source = sqlite3.connect(f"file:{source_database.resolve()}?immutable=1", uri=True)
        source.row_factory = sqlite3.Row
    try:
        run = source.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if run is None:
            raise ValueError("No run is available.")
        run_id = run["id"]
        before_snapshots = source.execute("SELECT COUNT(*) FROM brain_snapshots WHERE run_id=?", (run_id,)).fetchone()[0]
        before_brains = source.execute("SELECT COUNT(*) FROM brains WHERE run_id=?", (run_id,)).fetchone()[0]
        generations = [row[0] for row in source.execute("SELECT DISTINCT generation FROM binnians WHERE run_id=? ORDER BY generation", (run_id,))]
        selected: list[sqlite3.Row] = []
        for generation in generations:
            # A successful old-age life is the representative. Highest health
            # breaks ties. Otherwise retain the latest actual death; if nobody
            # has died yet, retain the latest available living snapshot.
            candidate = source.execute(
                """SELECT name, death_cause FROM binnians
                WHERE run_id=? AND generation=? AND death_cause='old_age'
                ORDER BY health_points DESC, died_at DESC LIMIT 1""",
                (run_id, generation),
            ).fetchone()
            snapshot_type = "death"
            if candidate is None:
                candidate = source.execute(
                    """SELECT name, death_cause FROM binnians
                    WHERE run_id=? AND generation=? AND died_at IS NOT NULL
                    ORDER BY died_at DESC LIMIT 1""",
                    (run_id, generation),
                ).fetchone()
            if candidate is None:
                candidate = source.execute(
                    "SELECT name, NULL AS death_cause FROM binnians WHERE run_id=? AND generation=? ORDER BY born_at DESC LIMIT 1",
                    (run_id, generation),
                ).fetchone()
                snapshot_type = "active"
            snapshot = source.execute(
                """SELECT world_seconds, health_points, learning_updates, hidden_weights, hidden_biases, output_weights, output_biases
                FROM brain_snapshots WHERE run_id=? AND binian_name=?
                ORDER BY CASE WHEN snapshot_type='death' THEN 0 ELSE 1 END, id DESC LIMIT 1""",
                (run_id, candidate["name"]),
            ).fetchone()
            if snapshot is None:
                continue
            selected.append((generation, candidate["name"], snapshot_type, candidate["death_cause"], *snapshot))

        connection.execute("BEGIN IMMEDIATE")
        connection.execute("DELETE FROM generation_brains WHERE run_id=?", (run_id,))
        connection.executemany(
            """INSERT INTO generation_brains(run_id, generation, binian_name, snapshot_type, death_cause, world_seconds, health_points, learning_updates, hidden_weights, hidden_biases, output_weights, output_biases)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [(run_id, *row) for row in selected],
        )
        connection.execute("DELETE FROM brain_snapshots WHERE run_id=?", (run_id,))
        connection.execute("DELETE FROM brains WHERE run_id=?", (run_id,))
        connection.commit()
        return before_snapshots, before_brains, len(selected)
    finally:
        if source is not connection:
            source.close()
        connection.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--source", type=Path, help="Immutable pre-compaction SQLite base file to read from.")
    args = parser.parse_args()
    snapshots, brains, representatives = compact(args.database, args.source)
    print(f"Compacted {snapshots} snapshots and {brains} birth brains into {representatives} generation representatives.")


if __name__ == "__main__":
    main()
