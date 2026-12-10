from __future__ import annotations

import argparse
import math
import random
import signal
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from .database import ExperimentDatabase
from .worlds import WorldConfig, load_world


DAY_SECONDS = 60 * 60
NIGHT_SECONDS = 30 * 60
WORLD_CYCLE_SECONDS = DAY_SECONDS + NIGHT_SECONDS
LIFESPAN_SECONDS = 4 * WORLD_CYCLE_SECONDS
HUNGER_EMPTY_SECONDS = 45 * 60
STARVATION_GRACE_SECONDS = 5 * 60
COLD_DEATH_SECONDS = 10 * 60
INITIAL_POPULATION = 10
REPLENISH_AT = 2
REPLENISH_COUNT = 4
LEARNING_RATE = 0.015
DISCOUNT_FACTOR = 0.97
EXPLORATION_RATE = 0.10
BRAIN_SNAPSHOT_SECONDS = 60
MATE_APPEAL_SECONDS = 2 * 60 * 60
MODEL_ID = "binnion_V1.0"

Action = Literal["eat", "cave", "leave_cave", "stay"]
ACTIONS: tuple[Action, ...] = ("eat", "cave", "leave_cave", "stay")


def apply_world_config(config: WorldConfig) -> None:
    """Apply an immutable world configuration before its simulation starts."""
    global DAY_SECONDS, NIGHT_SECONDS, WORLD_CYCLE_SECONDS, LIFESPAN_SECONDS
    global HUNGER_EMPTY_SECONDS, STARVATION_GRACE_SECONDS, COLD_DEATH_SECONDS
    global INITIAL_POPULATION, REPLENISH_AT, REPLENISH_COUNT, LEARNING_RATE
    global EXPLORATION_RATE, DISCOUNT_FACTOR, MATE_APPEAL_SECONDS, MODEL_ID
    DAY_SECONDS = config.day_minutes * 60
    NIGHT_SECONDS = config.night_minutes * 60
    WORLD_CYCLE_SECONDS = DAY_SECONDS + NIGHT_SECONDS
    LIFESPAN_SECONDS = config.lifespan_days * WORLD_CYCLE_SECONDS
    HUNGER_EMPTY_SECONDS = config.hunger_minutes * 60
    STARVATION_GRACE_SECONDS = config.starvation_grace_minutes * 60
    COLD_DEATH_SECONDS = config.cold_death_minutes * 60
    INITIAL_POPULATION, REPLENISH_AT, REPLENISH_COUNT = config.initial_population, config.replenish_at, config.replenish_count
    LEARNING_RATE, EXPLORATION_RATE, DISCOUNT_FACTOR = config.learning_rate, config.exploration_rate, config.discount_factor
    MATE_APPEAL_SECONDS = config.mate_appeal_hours * 60 * 60
    MODEL_ID = config.model_id


class Brain:
    """One Binian's independent online Q-learning policy."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.input_size = 4
        self.hidden_size = 6
        self.output_size = 4
        self.hidden_weights = [[rng.uniform(-1.0, 1.0) for _ in range(self.input_size)] for _ in range(self.hidden_size)]
        self.hidden_biases = [rng.uniform(-1.0, 1.0) for _ in range(self.hidden_size)]
        self.output_weights = [[rng.uniform(-1.0, 1.0) for _ in range(self.hidden_size)] for _ in range(self.output_size)]
        self.output_biases = [rng.uniform(-1.0, 1.0) for _ in range(self.output_size)]

    def forward(self, senses: list[float]) -> tuple[list[float], list[float]]:
        hidden = [math.tanh(sum(w * x for w, x in zip(row, senses)) + bias) for row, bias in zip(self.hidden_weights, self.hidden_biases)]
        values = [sum(w * x for w, x in zip(row, hidden)) + bias for row, bias in zip(self.output_weights, self.output_biases)]
        return hidden, values

    def choose(self, senses: list[float]) -> tuple[int, Action]:
        if self.rng.random() < EXPLORATION_RATE:
            index = self.rng.randrange(self.output_size)
        else:
            _, values = self.forward(senses)
            index = max(range(self.output_size), key=values.__getitem__)
        return index, ACTIONS[index]

    def learn(self, senses: list[float], action_index: int, health_change: float, next_senses: list[float], terminal: bool) -> None:
        """One temporal-difference gradient update after one lived action."""
        hidden, values = self.forward(senses)
        next_value = 0.0 if terminal else max(self.forward(next_senses)[1])
        error = health_change + DISCOUNT_FACTOR * next_value - values[action_index]
        old_output_row = self.output_weights[action_index][:]
        for j in range(self.hidden_size):
            self.output_weights[action_index][j] += LEARNING_RATE * error * hidden[j]
        self.output_biases[action_index] += LEARNING_RATE * error
        for j in range(self.hidden_size):
            hidden_error = error * old_output_row[j] * (1.0 - hidden[j] ** 2)
            for i in range(self.input_size):
                self.hidden_weights[j][i] += LEARNING_RATE * hidden_error * senses[i]
            self.hidden_biases[j] += LEARNING_RATE * hidden_error

    @classmethod
    def inherit(cls, first: Brain, second: Brain, rng: random.Random) -> Brain:
        """Create a child brain by selecting each parameter from either parent."""
        child = cls(rng)
        for child_row, first_row, second_row in zip(child.hidden_weights, first.hidden_weights, second.hidden_weights):
            for i in range(len(child_row)):
                child_row[i] = rng.choice((first_row[i], second_row[i]))
        for i in range(len(child.hidden_biases)):
            child.hidden_biases[i] = rng.choice((first.hidden_biases[i], second.hidden_biases[i]))
        for child_row, first_row, second_row in zip(child.output_weights, first.output_weights, second.output_weights):
            for i in range(len(child_row)):
                child_row[i] = rng.choice((first_row[i], second_row[i]))
        for i in range(len(child.output_biases)):
            child.output_biases[i] = rng.choice((first.output_biases[i], second.output_biases[i]))
        return child


@dataclass
class Binian:
    name: str
    generation: int
    serial_number: int
    brain: Brain
    hunger: float = 1.0
    temperature: float = 0.5
    mate_appeal: float = 0.0
    sheltered: bool = False
    alive: bool = True
    born_at: float = 0.0
    died_at: float | None = None
    death_cause: str | None = None
    ate_count: int = 0
    cave_seconds: float = 0.0
    stay_seconds: float = 0.0
    health_points: float = 0.0
    learning_updates: int = 0
    first_parent: str | None = None
    second_parent: str | None = None
    last_action: Action = "stay"
    starvation_seconds: float = 0.0

    def senses(self) -> list[float]:
        return [self.hunger, self.temperature, self.mate_appeal, 1.0 if self.sheltered else 0.0]


@dataclass
class World:
    time_seconds: float = 0.0
    serial_number: int = 0
    population: list[Binian] = field(default_factory=list)
    lifetimes: list[dict] = field(default_factory=list)

    def is_day(self) -> bool:
        return (self.time_seconds % WORLD_CYCLE_SECONDS) < DAY_SECONDS

    def counters(self) -> tuple[int, int, int]:
        days = int(self.time_seconds // WORLD_CYCLE_SECONDS) + (1 if self.is_day() else 0)
        nights = int((self.time_seconds % WORLD_CYCLE_SECONDS) >= DAY_SECONDS) + int(self.time_seconds // WORLD_CYCLE_SECONDS)
        whole_cycles = int(self.time_seconds // WORLD_CYCLE_SECONDS)
        return days, nights, whole_cycles


class Experiment:
    def __init__(self, seed: int | None, database_path: Path) -> None:
        self.rng = random.Random(seed)
        self.world = World()
        self.database = ExperimentDatabase(database_path)
        if self.database.is_world_closed():
            raise RuntimeError("This world is closed and cannot be started again.")
        self.run_id = self.database.start_run(seed)
        self.next_snapshot = BRAIN_SNAPSHOT_SECONDS
        self.next_exploration_check = 0.0
        self._spawn(INITIAL_POPULATION, generation=1)
        self.database.save_state(self.run_id, self.world)

    def _spawn(self, count: int, generation: int) -> None:
        for _ in range(count):
            self.world.serial_number += 1
            serial = self.world.serial_number
            binian = Binian(name=f"b-{generation}-{serial}", generation=generation, serial_number=serial, brain=Brain(self.rng), born_at=self.world.time_seconds)
            self.world.population.append(binian)
            self.event("birth", binian, {"generation": generation})

    def _spawn_child(self, first_parent: Binian, second_parent: Binian) -> None:
        self.world.serial_number += 1
        generation = self.child_generation(first_parent, second_parent)
        serial = self.world.serial_number
        child = Binian(
            name=f"b-{generation}-{serial}",
            generation=generation,
            serial_number=serial,
            brain=Brain.inherit(first_parent.brain, second_parent.brain, self.rng),
            born_at=self.world.time_seconds,
            first_parent=first_parent.name,
            second_parent=second_parent.name,
        )
        self.world.population.append(child)
        self.event("birth", child, {"generation": generation, "first_parent": first_parent.name, "second_parent": second_parent.name})

    @staticmethod
    def child_generation(first_parent: Binian, second_parent: Binian) -> int:
        """A child is one generation beyond its most advanced parent."""
        return max(first_parent.generation, second_parent.generation) + 1

    def event(self, kind: str, binian: Binian | None = None, extra: dict | None = None) -> None:
        self.database.record_event(self.run_id, self.world.time_seconds, kind, binian.name if binian else None, extra or {})

    def step(self, dt: float) -> None:
        global EXPLORATION_RATE
        self.world.time_seconds += dt
        if self.world.time_seconds >= self.next_exploration_check:
            override = self.database.exploration_rate_override()
            if override is not None:
                EXPLORATION_RATE = override
            self.next_exploration_check = self.world.time_seconds + 60.0
        for binian in self.world.population:
            if binian.alive:
                self._step_binian(binian, dt)
        self.database.prune_actions(self.run_id, self.world.time_seconds - 15 * 60)
        self._mate_ready_binnians()
        if sum(b.alive for b in self.world.population) <= REPLENISH_AT:
            self._spawn(REPLENISH_COUNT, generation=1)
        self.database.save_state(self.run_id, self.world)

    def _mate_ready_binnians(self) -> None:
        ready = [b for b in self.world.population if b.alive and b.mate_appeal >= 1.0]
        self.rng.shuffle(ready)
        for index in range(0, len(ready) - 1, 2):
            first_parent, second_parent = ready[index], ready[index + 1]
            self._spawn_child(first_parent, second_parent)
            first_parent.mate_appeal = 0.0
            second_parent.mate_appeal = 0.0
            self.event("mating", first_parent, {"second_parent": second_parent.name})

    def _step_binian(self, b: Binian, dt: float) -> None:
        is_day = self.world.is_day()
        senses = b.senses()
        action_index, action = b.brain.choose(senses)
        b.last_action = action
        self.database.record_action(self.run_id, self.world.time_seconds, b.name, action)
        old_hunger, old_temperature = b.hunger, b.temperature
        ate_successfully = False
        ate_while_sheltered = action == "eat" and b.sheltered
        if action == "eat":
            # Food is outside. Eating while sheltered has no effect; leaving is
            # a separate decision that must happen first.
            if not b.sheltered and is_day and b.hunger <= 0.90:
                b.hunger = 1.0
                b.ate_count += 1
                ate_successfully = True
        elif action == "cave":
            b.sheltered = True
        elif action == "leave_cave":
            b.sheltered = False
        else:
            b.stay_seconds += dt

        b.hunger = max(0.0, b.hunger - dt / HUNGER_EMPTY_SECONDS)
        if b.sheltered:
            b.cave_seconds += dt
            b.temperature += (0.5 - b.temperature) * min(1.0, dt / 30.0)
        elif is_day:
            b.temperature += (0.5 - b.temperature) * min(1.0, dt / 30.0)
        else:
            b.temperature = max(0.0, b.temperature - dt * 0.5 / COLD_DEATH_SECONDS)

        cause: str | None = None
        if b.hunger <= 0:
            b.starvation_seconds += dt
            if b.starvation_seconds >= STARVATION_GRACE_SECONDS:
                cause = "starvation"
        if b.temperature <= 0:
            cause = "cold"
        if self.world.time_seconds - b.born_at >= LIFESPAN_SECONDS:
            cause = "old_age"

        hunger_gain = b.hunger - old_hunger
        temperature_gain = abs(old_temperature - 0.5) - abs(b.temperature - 0.5)
        wellbeing = (b.hunger + max(0.0, 1.0 - 2.0 * abs(b.temperature - 0.5))) / 2.0
        b.mate_appeal = min(1.0, max(0.0, b.mate_appeal + ((2.0 * wellbeing - 1.0) * dt / MATE_APPEAL_SECONDS)))
        health_change = 0.02 + 0.60 * hunger_gain + 0.40 * temperature_gain
        if MODEL_ID in {"binnion_V2.0", "binnion_V3.0"} and ate_successfully:
            health_change += 8.0 * (1.0 - old_hunger)
        if MODEL_ID == "binnion_V3.0" and ate_while_sheltered:
            # Food is outside, so attempting to eat from inside the cave is a
            # deliberately unproductive choice that receives clear feedback.
            health_change -= 0.20
        # Reaching the configured lifespan is a neutral, successful end of a
        # life—not a survival failure. Starvation and cold remain penalties.
        if cause and cause != "old_age":
            health_change -= 20.0
        b.health_points += health_change
        b.brain.learn(senses, action_index, health_change, b.senses(), terminal=cause is not None)
        b.learning_updates += 1
        if cause:
            self._die(b, cause)

    def _die(self, b: Binian, cause: str) -> None:
        if not b.alive:
            return
        b.alive, b.death_cause, b.died_at = False, cause, self.world.time_seconds
        self.database.save_generation_brain(self.run_id, b, "death", self.world.time_seconds, cause)
        self.world.lifetimes.append({"name": b.name, "death_cause": cause})
        self.event("death", b, {"cause": cause, "health_points": b.health_points})

    def close(self) -> None:
        for b in self.world.population:
            if b.alive:
                self.database.save_generation_brain(self.run_id, b, "stop", self.world.time_seconds, "stopped")
        self.database.save_state(self.run_id, self.world)
        self.database.stop_run(self.run_id)

    def status(self) -> str:
        days, nights, cycles = self.world.counters()
        alive = [b for b in self.world.population if b.alive]
        actions = {a: sum(b.last_action == a for b in alive) for a in ACTIONS}
        return f"elapsed={self.world.time_seconds:7.0f}s | {'DAY' if self.world.is_day() else 'NIGHT'} | days={days} nights={nights} cycles={cycles} | alive={len(alive)} | actions={actions} | deaths={len(self.world.lifetimes)}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Binians evolution experiment.")
    parser.add_argument("--status-every", type=float, default=60.0, help="Print interval in real seconds.")
    parser.add_argument("--seed", type=int, default=None, help="Optional deterministic random seed.")
    parser.add_argument("--database", type=Path, default=Path("data/binians.db"), help="SQLite database path.")
    parser.add_argument("--world", help="Immutable world name created in the dashboard.")
    parser.add_argument("--worlds-dir", type=Path, default=Path("data/worlds"))
    args = parser.parse_args()
    if args.status_every <= 0:
        parser.error("--status-every must be positive")
    database, seed = args.database, args.seed
    if args.world:
        config = load_world(args.worlds_dir, args.world)
        apply_world_config(config)
        database = config.database_path(args.worlds_dir)
        seed = config.seed if args.seed is None else args.seed
    experiment = Experiment(seed, database)
    print("Binians started. Each living Binian learns independently after every real-second action. Ctrl+C stops safely.")
    print(experiment.status())
    running = True
    def stop(*_: object) -> None:
        nonlocal running
        running = False
    signal.signal(signal.SIGINT, stop)
    next_status = args.status_every
    previous = time.monotonic()
    pending_seconds = 0.0
    while running:
        now = time.monotonic()
        elapsed = now - previous
        previous = now
        pending_seconds += elapsed
        while pending_seconds >= 1.0:
            # One neural decision for every living Binian per real second.
            experiment.step(1.0)
            pending_seconds -= 1.0
            if experiment.database.is_world_closed():
                print("World was closed from the dashboard. Stopping safely.")
                running = False
                break
            if experiment.world.time_seconds >= next_status:
                print(experiment.status())
                next_status += args.status_every
        time.sleep(0.02)
    experiment.close()
    print("Stopped.")
    print(experiment.status())


if __name__ == "__main__":
    main()
