from __future__ import annotations

import argparse
import sqlite3
import time
from pathlib import Path


def display(connection: sqlite3.Connection, run_id: int) -> None:
    world = connection.execute("SELECT * FROM world_state WHERE run_id=?", (run_id,)).fetchone()
    status = connection.execute("SELECT status FROM runs WHERE id=?", (run_id,)).fetchone()[0]
    if not world:
        print(f"Run {run_id} has not written state yet.")
        return
    print(f"Run {run_id} [{status}] | {'DAY' if world['is_day'] else 'NIGHT'} | elapsed={world['world_seconds']:.0f}s | days={world['day_count']} nights={world['night_count']} cycles={world['cycle_count']}")
    print(f"Alive: {world['alive_count']} | births: {world['total_births']} | deaths: {world['total_deaths']}")
    print("\nLiving Binnians")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(binnians)")}
    has_learning = {"health_points", "learning_updates"}.issubset(columns)
    learning_fields = ", health_points, learning_updates" if has_learning else ""
    rows = connection.execute(f"SELECT name, hunger, temperature, mate_appeal, sheltered, last_action, ate_count, cave_seconds, stay_seconds{learning_fields} FROM binnians WHERE run_id=? AND alive=1 ORDER BY serial_number", (run_id,)).fetchall()
    for b in rows:
        learning = f" hp={b['health_points']:.2f} updates={b['learning_updates']}" if has_learning else " hp=unavailable updates=unavailable"
        print(f"  {b['name']:<10} hunger={b['hunger']:.3f} temp={b['temperature']:.3f} appeal={b['mate_appeal']:.3f} sheltered={'yes' if b['sheltered'] else 'no ':<3} action={b['last_action']:<4}{learning} ate={b['ate_count']} cave_s={b['cave_seconds']:.0f} stay_s={b['stay_seconds']:.0f}")
    deaths = connection.execute("SELECT name, death_cause, died_at, ate_count FROM binnians WHERE run_id=? AND alive=0 ORDER BY died_at DESC LIMIT 5", (run_id,)).fetchall()
    if deaths:
        print("\nRecent deaths")
        for b in deaths:
            print(f"  {b['name']:<10} cause={b['death_cause']:<10} at={b['died_at']:.0f}s ate={b['ate_count']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Read Binians status from SQLite without modifying the simulation.")
    parser.add_argument("--database", type=Path, default=Path("data/binians.db"))
    parser.add_argument("--run", type=int, default=None, help="Run ID; default is latest.")
    parser.add_argument("--watch", type=float, default=None, metavar="SECONDS", help="Refresh continuously.")
    args = parser.parse_args()
    if args.watch is not None and args.watch <= 0:
        parser.error("--watch must be positive")
    try:
        connection = sqlite3.connect(f"file:{args.database.resolve()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
    except sqlite3.OperationalError:
        parser.error(f"database not found: {args.database}; start the simulator first")
    row = connection.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
    run_id = args.run or (int(row[0]) if row else None)
    if run_id is None:
        parser.error("database contains no runs")
    try:
        while True:
            if args.watch:
                print("\033[2J\033[H", end="")
            display(connection, run_id)
            if not args.watch:
                break
            time.sleep(args.watch)
    except KeyboardInterrupt:
        pass
    finally:
        connection.close()


if __name__ == "__main__":
    main()
