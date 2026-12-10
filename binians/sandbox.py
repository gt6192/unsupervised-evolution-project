from __future__ import annotations

import argparse
import json
import random
import signal
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import __main__ as core
from .database import ExperimentDatabase
from .worlds import MODELS, WORLD_NAME, WorldConfig


@dataclass(frozen=True)
class SandboxConfig(WorldConfig):
    generation_hours: float = 2.0

    def database_path(self, worlds_dir: Path) -> Path:
        return worlds_dir / f"_sandbox-{self.name}.db"


def sandbox_config_path(worlds_dir: Path, name: str) -> Path:
    return worlds_dir / f"_sandbox-{name}.world.json"


def create_sandbox_world(worlds_dir: Path, config: SandboxConfig) -> SandboxConfig:
    if not WORLD_NAME.fullmatch(config.name):
        raise ValueError("Name must use lowercase letters, numbers, and hyphens; start with a letter.")
    if (config.generation_hours <= 0 or config.day_minutes <= 0 or config.night_minutes <= 0
            or config.lifespan_days <= 0 or config.hunger_minutes <= 0
            or config.starvation_grace_minutes <= 0 or config.cold_death_minutes <= 0):
        raise ValueError("Generation checkpoint, day, night, lifespan, hunger, and death timers must be positive.")
    if config.initial_population < 2 or config.learning_rate <= 0 or not 0 <= config.exploration_rate <= 1:
        raise ValueError("Population must be at least 2; learning and exploration values are invalid.")
    if config.model_id not in MODELS:
        raise ValueError("Unknown model selection.")
    worlds_dir.mkdir(parents=True, exist_ok=True)
    path = sandbox_config_path(worlds_dir, config.name)
    if path.exists() or config.database_path(worlds_dir).exists():
        raise FileExistsError("A sandbox world with this name already exists.")
    path.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
    config.database_path(worlds_dir).touch()
    return config


def load_sandbox_world(worlds_dir: Path, name: str) -> SandboxConfig:
    path = sandbox_config_path(worlds_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"Sandbox world does not exist: {name}")
    values = json.loads(path.read_text(encoding="utf-8"))
    values["model_id"] = {"classic-v1": "binnion_V1.0", "hunger-aware-v2": "binnion_V2.0"}.get(values.get("model_id"), values.get("model_id", "binnion_V1.0"))
    return SandboxConfig(**values)


def list_sandbox_worlds(worlds_dir: Path) -> list[SandboxConfig]:
    return [load_sandbox_world(worlds_dir, path.name.removeprefix("_sandbox-").removesuffix(".world.json")) for path in sorted(worlds_dir.glob("_sandbox-*.world.json"))]


def saved_brain_path(worlds_dir: Path, model_id: str) -> Path:
    return worlds_dir.parent / "sandbox_brains" / f"{model_id}.json"


class SandboxExperiment(core.Experiment):
    """A continuous experiment where every Binian updates one shared brain."""

    def __init__(self, config: SandboxConfig, worlds_dir: Path, seed: int | None) -> None:
        core.apply_world_config(config)
        self.config = config
        self.rng = random.Random(seed)
        self.world = core.World()
        self.database = ExperimentDatabase(config.database_path(worlds_dir))
        if self.database.is_world_closed():
            raise RuntimeError("This sandbox world is closed and cannot be started again.")
        self.database.connection.execute("CREATE TABLE IF NOT EXISTS sandbox_control (id INTEGER PRIMARY KEY CHECK (id = 1), pending_additions INTEGER NOT NULL DEFAULT 0)")
        self.database.connection.execute("CREATE TABLE IF NOT EXISTS sandbox_brain_state (run_id INTEGER PRIMARY KEY, updated_world_seconds REAL NOT NULL, hidden_weights TEXT NOT NULL, hidden_biases TEXT NOT NULL, output_weights TEXT NOT NULL, output_biases TEXT NOT NULL)")
        self.database.connection.commit()
        self.run_id = self.database.start_run(seed)
        self.next_snapshot = core.BRAIN_SNAPSHOT_SECONDS
        self.next_exploration_check = 0.0
        self.shared_brain = core.Brain(self.rng)
        path = saved_brain_path(worlds_dir, config.model_id)
        if path.exists():
            values = json.loads(path.read_text(encoding="utf-8"))
            self.shared_brain.hidden_weights = values["hidden_weights"]
            self.shared_brain.hidden_biases = values["hidden_biases"]
            self.shared_brain.output_weights = values["output_weights"]
            self.shared_brain.output_biases = values["output_biases"]
        self._spawn(config.initial_population, "initial_population")
        self._save_shared_brain()
        self.database.save_state(self.run_id, self.world)

    def _save_shared_brain(self) -> None:
        brain = self.shared_brain
        self.database.connection.execute("INSERT INTO sandbox_brain_state(run_id, updated_world_seconds, hidden_weights, hidden_biases, output_weights, output_biases) VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(run_id) DO UPDATE SET updated_world_seconds=excluded.updated_world_seconds, hidden_weights=excluded.hidden_weights, hidden_biases=excluded.hidden_biases, output_weights=excluded.output_weights, output_biases=excluded.output_biases", (self.run_id, self.world.time_seconds, json.dumps(brain.hidden_weights), json.dumps(brain.hidden_biases), json.dumps(brain.output_weights), json.dumps(brain.output_biases)))

    def _spawn(self, count: int, reason: str) -> None:
        for _ in range(count):
            self.world.serial_number += 1
            serial = self.world.serial_number
            # `generation` remains 0 only because the shared database schema
            # requires an integer. It has no meaning in Sandbox mode.
            binian = core.Binian(name=f"s-{serial}", generation=0, serial_number=serial, brain=self.shared_brain, born_at=self.world.time_seconds)
            self.world.population.append(binian)
            self.database.save_brain(self.run_id, binian.name, self.shared_brain, binian.born_at)
            self.database.save_brain_snapshot(self.run_id, binian, "birth", self.world.time_seconds)
            self.event("birth", binian, {"shared_brain": True, "reason": reason})

    def _consume_manual_additions(self) -> None:
        row = self.database.connection.execute("SELECT pending_additions FROM sandbox_control WHERE id=1").fetchone()
        pending = 0 if row is None else int(row[0])
        if pending:
            self.database.connection.execute("UPDATE sandbox_control SET pending_additions=0 WHERE id=1")
            self._spawn(pending, "manual_addition")
            self.event("sandbox_population_added", None, {"count": pending, "source": "manual"})

    def step(self, dt: float) -> None:
        self.world.time_seconds += dt
        if self.world.time_seconds >= self.next_exploration_check:
            override = self.database.exploration_rate_override()
            if override is not None:
                core.EXPLORATION_RATE = override
            self.next_exploration_check = self.world.time_seconds + 60.0
        for binian in self.world.population:
            if binian.alive:
                self._step_binian(binian, dt)
        self._consume_manual_additions()
        if sum(b.alive for b in self.world.population) <= self.config.replenish_at:
            self._spawn(self.config.replenish_count, "auto_replenish")
            self.event("sandbox_population_added", None, {"count": self.config.replenish_count, "source": "automatic"})
        self.database.prune_actions(self.run_id, self.world.time_seconds - 15 * 60)
        if self.world.time_seconds >= self.next_snapshot:
            for binian in self.world.population:
                if binian.alive:
                    self.database.save_brain_snapshot(self.run_id, binian, "periodic", self.world.time_seconds)
            self.next_snapshot += core.BRAIN_SNAPSHOT_SECONDS
        self._save_shared_brain()
        self.database.save_state(self.run_id, self.world)

    def _mate_ready_binnians(self) -> None:
        # Sandbox has no mating; births are manual or automatic replenishment.
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a Binnians shared-brain sandbox simulation.")
    parser.add_argument("--world", required=True, help="Sandbox world name.")
    parser.add_argument("--worlds-dir", type=Path, default=Path("data/worlds"))
    parser.add_argument("--status-every", type=float, default=60.0)
    parser.add_argument("--speed", type=float, default=60.0, help="Simulated seconds per real second (default: 60).")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    if args.speed <= 0 or args.status_every <= 0:
        parser.error("--speed and --status-every must be positive")
    config = load_sandbox_world(args.worlds_dir, args.world)
    seed = config.seed if args.seed is None else args.seed
    experiment = SandboxExperiment(config, args.worlds_dir, seed)
    print("Sandbox started. All Binnians share one learning brain. Ctrl+C stops safely.")
    running = True

    def stop(*_: object) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    previous, pending, next_status = time.monotonic(), 0.0, args.status_every
    next_close_check = previous
    while running:
        now = time.monotonic()
        # Closing a world must stop the terminal promptly even at a very low
        # simulation speed, when a simulated second may take a long time.
        if now >= next_close_check:
            if experiment.database.is_world_closed():
                print("Sandbox world was closed from the dashboard. Stopping safely.")
                running = False
                break
            next_close_check = now + 1.0
        pending += (now - previous) * args.speed
        previous = now
        while pending >= 1.0:
            experiment.step(1.0)
            pending -= 1.0
            if experiment.database.is_world_closed():
                running = False
                break
            if experiment.world.time_seconds >= next_status:
                print(experiment.status())
                next_status += args.status_every
        time.sleep(0.02)
    experiment.close()
    print("Sandbox stopped.")


if __name__ == "__main__":
    main()
