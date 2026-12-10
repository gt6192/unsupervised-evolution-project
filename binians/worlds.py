from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path


WORLD_NAME = re.compile(r"^[a-z][a-z0-9-]{2,31}$")
MODELS = {
    "binnion_V1.0": "Binnion V1.0 — original health reward",
    "binnion_V2.0": "Binnion V2.0 — urgent meals earn larger rewards",
    "binnion_V3.0": "Binnion V3.0 — hunger-aware meals; sheltered eating is penalized",
}


@dataclass(frozen=True)
class WorldConfig:
    name: str
    day_minutes: float = 60
    night_minutes: float = 30
    lifespan_days: int = 4
    hunger_minutes: float = 45
    starvation_grace_minutes: float = 5
    cold_death_minutes: float = 10
    initial_population: int = 10
    replenish_at: int = 2
    replenish_count: int = 4
    mate_appeal_hours: float = 2
    learning_rate: float = 0.015
    exploration_rate: float = 0.10
    discount_factor: float = 0.97
    model_id: str = "binnion_V1.0"
    seed: int | None = None

    def database_path(self, worlds_dir: Path) -> Path:
        return worlds_dir / f"{self.name}.db"


def config_path(worlds_dir: Path, name: str) -> Path:
    return worlds_dir / f"{name}.world.json"


def create_world(worlds_dir: Path, config: WorldConfig) -> WorldConfig:
    if not WORLD_NAME.fullmatch(config.name):
        raise ValueError("Name must use lowercase letters, numbers, and hyphens; start with a letter.")
    if (config.day_minutes <= 0 or config.night_minutes <= 0 or config.lifespan_days <= 0
            or config.hunger_minutes <= 0 or config.starvation_grace_minutes <= 0
            or config.cold_death_minutes <= 0):
        raise ValueError("Day, night, lifespan, hunger, and death timers must be positive.")
    if config.initial_population < 2 or config.learning_rate <= 0 or not 0 <= config.exploration_rate <= 1:
        raise ValueError("Population must be at least 2; learning and exploration values are invalid.")
    if config.model_id not in MODELS:
        raise ValueError("Unknown model selection.")
    worlds_dir.mkdir(parents=True, exist_ok=True)
    path = config_path(worlds_dir, config.name)
    if path.exists() or config.database_path(worlds_dir).exists():
        raise FileExistsError("A world with this name already exists; world names are permanent.")
    path.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
    sqlite3.connect(config.database_path(worlds_dir)).close()
    return config


def load_world(worlds_dir: Path, name: str) -> WorldConfig:
    path = config_path(worlds_dir, name)
    if not path.exists():
        raise FileNotFoundError(f"World does not exist: {name}")
    values = json.loads(path.read_text(encoding="utf-8"))
    values["model_id"] = {"classic-v1": "binnion_V1.0", "hunger-aware-v2": "binnion_V2.0"}.get(values.get("model_id"), values.get("model_id", "binnion_V1.0"))
    return WorldConfig(**values)


def list_worlds(worlds_dir: Path) -> list[WorldConfig]:
    # Sandbox configurations deliberately live beside normal worlds, but are
    # a different experiment type and must never appear in this picker.
    return [
        load_world(worlds_dir, path.name.removesuffix(".world.json"))
        for path in sorted(worlds_dir.glob("*.world.json"))
        if not path.name.startswith("_sandbox-")
    ]
