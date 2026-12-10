from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
import uvicorn

from .database import ExperimentDatabase
from .sandbox import SandboxConfig, create_sandbox_world, list_sandbox_worlds, load_sandbox_world, saved_brain_path
from .worlds import MODELS, WorldConfig, create_world, list_worlds, load_world


CLOCK_FUNCTION = "function worldClock(s){const minutes=Math.floor((s%5400)*24/90);return `${String(Math.floor(minutes/60)).padStart(2,'0')}:${String(minutes%60).padStart(2,'0')}`}"
CLOCK_FUNCTION_BY_WORLD = "function worldClock(s,cycleSeconds=5400){const minutes=Math.floor((s%cycleSeconds)*1440/cycleSeconds);return `${String(Math.floor(minutes/60)).padStart(2,'0')}:${String(minutes%60).padStart(2,'0')}`}"


def read_dashboard(database: Path, population_limit: int | None = None, life_status: str = "all") -> dict:
    if not database.exists():
        raise FileNotFoundError
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        run = connection.execute("SELECT id, status, started_at FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not run:
            raise LookupError
        world = connection.execute("SELECT * FROM world_state WHERE run_id=?", (run["id"],)).fetchone()
        columns = {row[1] for row in connection.execute("PRAGMA table_info(binnians)")}
        has_learning = {"health_points", "learning_updates"}.issubset(columns)
        learning_columns = ", health_points, learning_updates" if has_learning else ""
        if life_status not in {"all", "alive", "dead"}:
            raise ValueError("Unknown life status.")
        status_clause = "" if life_status == "all" else " AND alive=?"
        status_args: tuple[object, ...] = () if life_status == "all" else (int(life_status == "alive"),)
        count = connection.execute(f"SELECT COUNT(*) FROM binnians WHERE run_id=?{status_clause}", (run["id"], *status_args)).fetchone()[0]
        limit_clause = "" if population_limit is None else " LIMIT ?"
        query_args = (run["id"], *status_args) if population_limit is None else (run["id"], *status_args, population_limit)
        binnians = connection.execute(f"""SELECT name, generation, hunger, temperature, mate_appeal, sheltered, alive, death_cause, last_action, ate_count, cave_seconds, stay_seconds{learning_columns}, first_parent, second_parent FROM binnians WHERE run_id=?{status_clause} ORDER BY alive DESC, serial_number DESC{limit_clause}""", query_args).fetchall()
        events = connection.execute("SELECT world_seconds, event_type, binian_name, details FROM events WHERE run_id=? ORDER BY id DESC LIMIT 12", (run["id"],)).fetchall()
        try:
            control = connection.execute("SELECT status, closure_note, closed_at FROM world_control WHERE id=1").fetchone()
        except sqlite3.OperationalError:
            control = None
        return {
            "run": dict(run), "world": dict(world) if world else None,
            "binnians": [dict(row) for row in binnians],
            "population_rows_total": count,
            "events": [dict(row) for row in events], "has_learning": has_learning,
            "world_control": dict(control) if control else None,
        }
    finally:
        connection.close()


def read_graphs(database: Path, cycle_seconds: float = 5400, lifespan_days: float = 4, timeline: str = "day") -> dict:
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        run = connection.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not run:
            raise LookupError
        run_id = run["id"]
        world = connection.execute("SELECT world_seconds FROM world_state WHERE run_id=?", (run_id,)).fetchone()
        causes = connection.execute("SELECT COALESCE(death_cause, 'unknown') AS label, COUNT(*) AS value FROM binnians WHERE run_id=? AND alive=0 GROUP BY death_cause ORDER BY value DESC", (run_id,)).fetchall()
        generations = connection.execute("SELECT CAST(generation AS TEXT) AS label, COUNT(*) AS value FROM binnians WHERE run_id=? GROUP BY generation ORDER BY generation", (run_id,)).fetchall()
        current_generations = connection.execute("SELECT CAST(generation AS TEXT) AS label, COUNT(*) AS value FROM binnians WHERE run_id=? AND alive=1 GROUP BY generation ORDER BY generation", (run_id,)).fetchall()
        expectancy = connection.execute("SELECT CAST(generation AS TEXT) AS label, AVG(COALESCE(died_at, ?) - born_at) AS value FROM binnians WHERE run_id=? GROUP BY generation ORDER BY generation", (world["world_seconds"], run_id)).fetchall()
        events = connection.execute("SELECT world_seconds, event_type FROM events WHERE run_id=? AND event_type IN ('birth', 'death') ORDER BY world_seconds, id", (run_id,)).fetchall()
        changes: dict[float, int] = {}
        for event in events:
            second = event["world_seconds"]
            changes[second] = changes.get(second, 0) + (1 if event["event_type"] == "birth" else -1)
        if timeline not in {"day", "month"}:
            raise ValueError("Timeline must be day or month.")
        timeline_bucket = cycle_seconds * (30 if timeline == "month" else 1)
        population, grouped_population = 0, {}
        for second in sorted(changes):
            population += changes[second]
            grouped_population[int(second // timeline_bucket) * timeline_bucket] = population
        series = [{"x": second, "y": value} for second, value in sorted(grouped_population.items())]
        death_rows = connection.execute("SELECT died_at, death_cause FROM binnians WHERE run_id=? AND died_at IS NOT NULL", (run_id,)).fetchall()
        death_bucket = int(timeline_bucket)
        causes_over_time = ("cold", "starvation", "old_age")
        death_buckets: dict[int, dict[str, int]] = {}
        for row in death_rows:
            cause = row["death_cause"]
            if cause not in causes_over_time:
                continue
            bucket = int(float(row["died_at"]) // death_bucket) * death_bucket
            death_buckets.setdefault(bucket, {item: 0 for item in causes_over_time})[cause] += 1
        death_series = [{"label": f"{int(second / timeline_bucket) + 1}", **counts} for second, counts in sorted(death_buckets.items())]
        binnians = connection.execute("SELECT generation, born_at, died_at, alive, death_cause, ate_count, health_points FROM binnians WHERE run_id=?", (run_id,)).fetchall()
        groups: dict[str, list[sqlite3.Row]] = {}
        for binian in binnians:
            groups.setdefault(str(binian["generation"]), []).append(binian)
        intelligence = []
        birth_stddev = []
        for generation, members in sorted(groups.items(), key=lambda item: float(item[0])):
            ages = [max(1.0, (member["died_at"] if member["died_at"] is not None else world["world_seconds"]) - member["born_at"]) for member in members]
            life_progress = sum(min(1.0, age / (cycle_seconds * lifespan_days)) for age in ages) / len(members)
            survival_rate = sum(member["alive"] or member["death_cause"] == "old_age" for member in members) / len(members)
            meals_per_day = sum(member["ate_count"] / (age / cycle_seconds) for member, age in zip(members, ages)) / len(members)
            expected_meals = cycle_seconds / max(1.0, cycle_seconds / 4)
            feeding_score = min(1.0, meals_per_day / expected_meals)
            health_score = min(1.0, max(0.0, (sum(member["health_points"] for member in members) / len(members) + 10) / 30))
            score = 100 * (0.40 * life_progress + 0.25 * survival_rate + 0.20 * feeding_score + 0.15 * health_score)
            intelligence.append({"label": generation, "value": score})
            births = [float(member["born_at"]) for member in members]
            mean_birth = sum(births) / len(births)
            deviation_days = math.sqrt(sum((birth - mean_birth) ** 2 for birth in births) / len(births)) / cycle_seconds
            birth_stddev.append({"label": generation, "value": deviation_days})
        return {"causes": [dict(row) for row in causes], "generations": [dict(row) for row in generations], "current_generations": [dict(row) for row in current_generations], "expectancy": [dict(row) for row in expectancy], "population": series, "death_series": death_series, "timeline": timeline, "intelligence": intelligence, "birth_stddev": birth_stddev, "world_seconds": world["world_seconds"]}
    finally:
        connection.close()


def read_sandbox_graphs(database: Path, cycle_seconds: float) -> dict:
    """Metrics for a continuous shared-brain run, independent of generations."""
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        run = connection.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not run:
            raise LookupError
        run_id = run["id"]
        events = connection.execute("SELECT world_seconds, event_type FROM events WHERE run_id=? AND event_type IN ('birth', 'death') ORDER BY world_seconds, id", (run_id,)).fetchall()
        changes: dict[float, int] = {}
        bins: dict[int, dict[str, int]] = {}
        bucket = max(60, int(cycle_seconds / 12))
        for event in events:
            second = float(event["world_seconds"])
            change = 1 if event["event_type"] == "birth" else -1
            changes[second] = changes.get(second, 0) + change
            group = int(second // bucket) * bucket
            entry = bins.setdefault(group, {"births": 0, "deaths": 0})
            entry["births" if change > 0 else "deaths"] += 1
        population, population_series = 0, []
        for second, change in sorted(changes.items()):
            population += change
            population_series.append({"x": second / cycle_seconds, "y": population})
        birth_death = [{"label": f"{second / cycle_seconds:.1f}", "births": values["births"], "deaths": values["deaths"]} for second, values in sorted(bins.items())]
        death_rate = [{"x": second / cycle_seconds, "y": values["deaths"]} for second, values in sorted(bins.items())]
        causes = connection.execute("SELECT COALESCE(death_cause, 'unknown') AS label, COUNT(*) AS value FROM binnians WHERE run_id=? AND alive=0 GROUP BY death_cause ORDER BY value DESC", (run_id,)).fetchall()
        actions = connection.execute("SELECT last_action AS label, COUNT(*) AS value FROM binnians WHERE run_id=? AND alive=1 GROUP BY last_action ORDER BY value DESC", (run_id,)).fetchall()
        shelter_rows = connection.execute("SELECT sheltered, COUNT(*) AS value FROM binnians WHERE run_id=? AND alive=1 GROUP BY sheltered ORDER BY sheltered DESC", (run_id,)).fetchall()
        shelter = {"sheltered": 0, "outside": 0}
        for row in shelter_rows:
            shelter["sheltered" if row["sheltered"] else "outside"] = row["value"]
        health = connection.execute("SELECT health_points FROM binnians WHERE run_id=? AND alive=1", (run_id,)).fetchall()
        return {
            "population": population_series,
            "birth_death": birth_death,
            "death_rate": death_rate,
            "causes": [dict(row) for row in causes],
            "actions": [dict(row) for row in actions],
            "shelter": [{"label": "Sheltered", "value": shelter["sheltered"]}, {"label": "Outside", "value": shelter["outside"]}],
            "average_health": sum(row["health_points"] for row in health) / len(health) if health else 0,
            "alive": len(health),
        }
    finally:
        connection.close()


def read_patterns(database: Path) -> dict:
    connection = sqlite3.connect(f"file:{database.resolve()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    try:
        run = connection.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
        if not run:
            raise LookupError
        try:
            latest = connection.execute("SELECT MAX(world_seconds) FROM action_history WHERE run_id=?", (run["id"],)).fetchone()[0]
            cutoff = (latest or 0) - 15 * 60
            actions = connection.execute("SELECT binian_name, action FROM action_history WHERE run_id=? AND world_seconds>=? ORDER BY binian_name, world_seconds, id", (run["id"], cutoff)).fetchall()
        except sqlite3.OperationalError:
            actions = []
        compact: dict[str, list[str]] = {}
        for row in actions:
            sequence = compact.setdefault(row["binian_name"], [])
            if not sequence or sequence[-1] != row["action"]:
                sequence.append(row["action"])
        counts: dict[str, int] = {}
        for sequence in compact.values():
            for index in range(len(sequence) - 2):
                pattern = " → ".join(sequence[index:index + 3])
                counts[pattern] = counts.get(pattern, 0) + 1
        return {"patterns": [{"pattern": pattern, "count": count} for pattern, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:20]], "observed_actions": len(actions)}
    finally:
        connection.close()


def create_app(database: Path, worlds_dir: Path | None = None) -> FastAPI:
    app = FastAPI(title="Binians Dashboard")
    worlds_dir = worlds_dir or database.parent / "worlds"

    def selected_database(world: str | None) -> Path:
        if not world:
            return database
        try:
            return load_world(worlds_dir, world).database_path(worlds_dir)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Unknown world: {world}")

    def selected_sandbox_database(world: str) -> Path:
        try:
            return load_sandbox_world(worlds_dir, world).database_path(worlds_dir)
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Unknown sandbox world: {world}")

    def sandbox_world_rows() -> list[dict]:
        return [config.__dict__ | {"database": str(config.database_path(worlds_dir))} for config in list_sandbox_worlds(worlds_dir)]

    @app.get("/api/state")
    def state(world: str | None = None) -> dict:
        try:
            result = read_dashboard(selected_database(world))
            result["world_name"] = world or "default"
            if world:
                config = load_world(worlds_dir, world)
                result["clock_cycle_seconds"] = (config.day_minutes + config.night_minutes) * 60
                result["model_id"] = config.model_id
            else:
                result["clock_cycle_seconds"] = 90 * 60
                result["model_id"] = "binnion_V1.0"
            result["model_name"] = MODELS[result["model_id"]]
            return result
        except (FileNotFoundError, LookupError):
            raise HTTPException(status_code=503, detail="No Binians run has written data yet. Start the simulator first.")

    @app.get("/api/graphs")
    def graphs_data(world: str | None = None, timeline: str = "day") -> dict:
        try:
            if world:
                config = load_world(worlds_dir, world)
                cycle_seconds = (config.day_minutes + config.night_minutes) * 60
                lifespan_days = config.lifespan_days
                model_id = config.model_id
            else:
                config = WorldConfig(name="default")
                cycle_seconds, lifespan_days = 90 * 60, 4
                model_id = "binnion_V1.0"
            result = read_graphs(selected_database(world), cycle_seconds, lifespan_days, timeline)
            result["world_cycle_seconds"] = cycle_seconds
            result["model_name"] = MODELS[model_id]
            result["world_details"] = {
                "day_minutes": config.day_minutes, "night_minutes": config.night_minutes,
                "lifespan_days": config.lifespan_days, "hunger_minutes": config.hunger_minutes,
                "starvation_grace_minutes": config.starvation_grace_minutes,
                "cold_death_minutes": config.cold_death_minutes,
                "learning_rate": config.learning_rate, "exploration_rate": config.exploration_rate,
            }
            return result
        except (FileNotFoundError, LookupError):
            raise HTTPException(status_code=503, detail="No Binians run has written data yet. Start the simulator first.")

    @app.get("/api/patterns")
    def patterns_data(world: str | None = None) -> dict:
        try:
            return read_patterns(selected_database(world))
        except (FileNotFoundError, LookupError, ValueError):
            raise HTTPException(status_code=503, detail="No Binnians run has written data yet. Start the simulator first.")

    @app.get("/api/sandbox/state")
    def sandbox_state(world: str, status: str = "all") -> dict:
        try:
            config = load_sandbox_world(worlds_dir, world)
            # Sandbox can contain many thousands of Binnians; its dashboard is
            # summary-first and deliberately does not transfer table rows.
            result = read_dashboard(config.database_path(worlds_dir), population_limit=0, life_status=status)
            connection = sqlite3.connect(f"file:{config.database_path(worlds_dir).resolve()}?mode=ro", uri=True)
            try:
                override = connection.execute("SELECT exploration_rate FROM world_control WHERE id=1").fetchone()
            except sqlite3.OperationalError:
                override = None
            connection.close()
            active_exploration_rate = config.exploration_rate if override is None or override[0] is None else float(override[0])
            result["sandbox"] = {
                "replenish_at": config.replenish_at,
                "replenish_count": config.replenish_count,
                "exploration_rate": active_exploration_rate,
            }
            result["world_name"] = world
            result["model_name"] = MODELS[config.model_id]
            result["clock_cycle_seconds"] = (config.day_minutes + config.night_minutes) * 60
            return result
        except (FileNotFoundError, LookupError, ValueError, sqlite3.OperationalError):
            raise HTTPException(status_code=503, detail="No Sandbox run has written data yet. Start the sandbox simulator first.")

    @app.get("/api/sandbox/worlds")
    def sandbox_worlds() -> list[dict]:
        return sandbox_world_rows()

    @app.get("/api/sandbox/graphs")
    def sandbox_graphs(world: str) -> dict:
        try:
            config = load_sandbox_world(worlds_dir, world)
            result = read_sandbox_graphs(config.database_path(worlds_dir), (config.day_minutes + config.night_minutes) * 60)
            result["world_name"] = world
            result["model_name"] = MODELS[config.model_id]
            return result
        except (FileNotFoundError, LookupError, sqlite3.OperationalError):
            raise HTTPException(status_code=503, detail="No Sandbox run has written data yet. Start the sandbox simulator first.")

    @app.post("/api/sandbox/worlds")
    async def new_sandbox_world(request: Request) -> dict:
        try:
            payload = await request.json()
            config = create_sandbox_world(worlds_dir, SandboxConfig(**payload))
            return config.__dict__ | {"database": str(config.database_path(worlds_dir))}
        except (ValueError, TypeError, FileExistsError) as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.post("/api/sandbox/worlds/{world}/population")
    async def add_sandbox_population(world: str, request: Request) -> dict:
        try:
            payload = await request.json()
            count = int(payload["count"])
            if not 1 <= count <= 100_000:
                raise ValueError("Add between 1 and 100,000 Binnians at a time.")
            database_connection = ExperimentDatabase(selected_sandbox_database(world))
            database_connection.connection.execute("CREATE TABLE IF NOT EXISTS sandbox_control (id INTEGER PRIMARY KEY CHECK (id = 1), pending_additions INTEGER NOT NULL DEFAULT 0)")
            database_connection.connection.execute("INSERT INTO sandbox_control(id, pending_additions) VALUES (1, ?) ON CONFLICT(id) DO UPDATE SET pending_additions=pending_additions + excluded.pending_additions", (count,))
            database_connection.connection.commit()
            database_connection.connection.close()
            return {"world": world, "queued": count}
        except (KeyError, ValueError, TypeError) as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.post("/api/sandbox/worlds/{world}/exploration")
    async def update_sandbox_exploration(world: str, request: Request) -> dict:
        try:
            rate = float((await request.json())["rate"])
            database_connection = ExperimentDatabase(selected_sandbox_database(world))
            database_connection.set_exploration_rate(rate)
            database_connection.connection.close()
            return {"world": world, "exploration_rate": rate}
        except (KeyError, ValueError, TypeError) as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.post("/api/sandbox/worlds/{world}/close")
    async def close_sandbox_world(world: str, request: Request) -> dict:
        try:
            note = str((await request.json()).get("note", "")).strip()
            if not note:
                raise ValueError("A closure note is required.")
            database_connection = ExperimentDatabase(selected_sandbox_database(world))
            database_connection.request_world_close(note)
            database_connection.connection.close()
            return {"world": world, "status": "closed", "note": note}
        except (ValueError, TypeError) as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.post("/api/sandbox/worlds/{world}/save-brain")
    def save_sandbox_brain(world: str) -> dict:
        try:
            config = load_sandbox_world(worlds_dir, world)
            connection = sqlite3.connect(f"file:{config.database_path(worlds_dir).resolve()}?mode=ro", uri=True)
            connection.row_factory = sqlite3.Row
            run = connection.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
            if run is None:
                raise ValueError("Start this Sandbox world before saving its brain.")
            row = connection.execute("SELECT hidden_weights, hidden_biases, output_weights, output_biases FROM sandbox_brain_state WHERE run_id=?", (run["id"],)).fetchone()
            connection.close()
            if row is None:
                raise ValueError("No shared brain state has been written yet.")
            path = saved_brain_path(worlds_dir, config.model_id)
            path.parent.mkdir(parents=True, exist_ok=True)
            brain = {field: json.loads(row[field]) for field in ("hidden_weights", "hidden_biases", "output_weights", "output_biases")}
            path.write_text(json.dumps(brain, indent=2) + "\n", encoding="utf-8")
            return {"world": world, "model_id": config.model_id, "path": str(path)}
        except (FileNotFoundError, ValueError, sqlite3.OperationalError) as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.get("/", response_class=HTMLResponse)
    def home() -> str:
        return DASHBOARD_HTML.replace(CLOCK_FUNCTION, CLOCK_FUNCTION_BY_WORLD).replace('worldClock(w.world_seconds)', 'worldClock(w.world_seconds,d.clock_cycle_seconds)').replace("['Elapsed',`${Math.floor(w.world_seconds/60)}m ${Math.floor(w.world_seconds%60)}s`]", "['Elapsed (world days)',`${(w.world_seconds/d.clock_cycle_seconds).toFixed(2)} days`]").replace('Generation tree</a></div></nav>', 'Generation tree</a><a href="/graphs">Graphs</a><a href="/patterns">Patterns</a><a href="/worlds">Worlds</a></div></nav>', 1).replace('<th>State</th><th>Hunger</th>', '<th>State</th><th>Death reason</th><th>Hunger</th>').replace("</td><td>${bar(b.hunger)}", "</td><td>${b.alive?'—':esc(b.death_cause||'unknown')}</td><td>${bar(b.hunger)}").replace('</body>', WORLD_PICKER_SCRIPT + '</body>')

    @app.get("/tree", response_class=HTMLResponse)
    def tree() -> str:
        return TREE_HTML.replace(CLOCK_FUNCTION, CLOCK_FUNCTION_BY_WORLD).replace('worldClock(d.world.world_seconds)', 'worldClock(d.world.world_seconds,d.clock_cycle_seconds)').replace('Generation tree</a></div></nav>', 'Generation tree</a><a href="/graphs">Graphs</a><a href="/patterns">Patterns</a><a href="/worlds">Worlds</a></div></nav>', 1).replace('</body>', WORLD_PICKER_SCRIPT + '</body>')

    @app.get("/graphs", response_class=HTMLResponse)
    def graphs_page() -> str:
        table_style = """<style>.generation-table{max-height:260px;overflow:auto;border:1px solid var(--line)}.generation-table table{min-width:0;width:100%;margin:0}.generation-table th,.generation-table td{padding:9px 11px}.generation-table th:last-child,.generation-table td:last-child{text-align:right}.generation-table td:last-child{font-weight:700;color:var(--accent)}</style>"""
        table_script = """<script>function generationTable(id,items,suffix=''){const node=document.getElementById(id);node.innerHTML=items.length?`<table><thead><tr><th>Generation</th><th>Value</th></tr></thead><tbody>${items.map(item=>`<tr><td>${item.label}</td><td>${Number(item.value).toFixed(suffix?2:0)}${suffix}</td></tr>`).join('')}</tbody></table>`:'<span class="connection">No data yet.</span>'}</script>"""
        page = CHARTS_HTML.replace('survival 25%', 'survival / old-age completion 25%').replace('<canvas id="causes"></canvas>', '<div id="causes" class="legacy-pie"></div>').replace('<canvas id="expectancy"></canvas>', '<div id="expectancy" class="generation-table"></div>').replace('<canvas id="generations"></canvas>', '<div id="generations" class="generation-table"></div>').replace('<canvas id="intelligence"></canvas>', '<div id="intelligence" class="generation-table"></div>').replace('</head>', table_style + '</head>')
        page = page.replace("chart('causes','doughnut',d.causes.map(x=>x.label),d.causes.map(x=>x.value),'Deaths');", "legacyPie('causes',d.causes,'');").replace("chart('expectancy','doughnut',d.expectancy.map(x=>`Gen ${x.label}`),d.expectancy.map(x=>x.value/d.world_cycle_seconds),'Life expectancy');", "generationTable('expectancy',d.expectancy.map(x=>({label:`Gen ${x.label}`,value:x.value/d.world_cycle_seconds})),' days');").replace("chart('generations','doughnut',d.generations.map(x=>`Gen ${x.label}`),d.generations.map(x=>x.value),'All Binnians');", "generationTable('generations',d.generations.map(x=>({label:`Gen ${x.label}`,value:x.value}))); ").replace("chart('intelligence','doughnut',d.intelligence.map(x=>`Gen ${x.label}`),d.intelligence.map(x=>x.value),'Intelligence')", "generationTable('intelligence',d.intelligence.map(x=>({label:`Gen ${x.label}`,value:x.value})),'%');")
        return page.replace('const palette=', 'Chart.defaults.animation=false;const palette=').replace('charts[id].update()', "charts[id].update('none')").replace('</main><script>', LEGACY_PIE_SCRIPT + table_script + '</main><script>').replace('</body>', WORLD_PICKER_SCRIPT + GRAPH_TIMELINE_SCRIPT + GRAPH_PDF_SCRIPT + GRAPH_SCROLL_SCRIPT + '</body>')
        return GRAPHS_HTML.replace('<a class="active" href="/graphs">Graphs</a><a href="/worlds">Worlds</a>', '<a class="active" href="/graphs">Graphs</a><a href="/patterns">Patterns</a><a href="/worlds">Worlds</a>').replace("Life expectancy by generation", "Life expectancy by generation (world days)").replace("Number(x.value).toFixed(0)", "Number(x.value).toFixed(suffix?2:0)").replace('<div id="expectancy" class="bars"></div>', '<div id="expectancy" class="pie-chart"></div>').replace('<div id="generations" class="bars"></div>', '<div id="generations" class="pie-chart"></div>').replace("</div></main><script>", '<section class="panel chart"><h2>Current population by generation</h2><div id="current-generations" class="bars"></div></section><section class="panel chart"><h2>Survival intelligence by generation</h2><p class="hint">Score: lifespan progress 40% · survival rate 25% · feeding success 20% · learned health 15%.</p><div id="intelligence" class="pie-chart"></div></section></div></main><script>').replace("bars('#expectancy',d.expectancy,'s');", "bars('#expectancy',d.expectancy.map(x=>({...x,value:x.value/d.world_cycle_seconds})),' days');").replace("bars('#generations',d.generations);", "bars('#generations',d.generations);bars('#current-generations',d.current_generations);bars('#intelligence',d.intelligence,'%');").replace(
            "bars('#expectancy',d.expectancy,'s');", "bars('#expectancy',d.expectancy.map(x=>({...x,value:x.value/d.world_cycle_seconds})),' days');"
        ).replace(
            '<div id="causes" class="bars"></div>', '<div id="causes" class="pie-chart"></div>'
        ).replace('</body>', WORLD_PICKER_SCRIPT + PIE_CHART_SCRIPT + '</body>')

    @app.get("/patterns", response_class=HTMLResponse)
    def patterns_page() -> str:
        layout = '<style>.pattern-table{max-width:1120px;margin:0 auto}.pattern-table table{min-width:0;width:100%;table-layout:fixed}.pattern-table th:first-child,.pattern-table td:first-child{width:64px}.pattern-table th:last-child,.pattern-table td:last-child{width:130px;text-align:right}.pattern{overflow-wrap:anywhere}@media(max-width:640px){.pattern-table{padding:12px}.pattern-table th,.pattern-table td{padding:9px 5px}.pattern{font-size:13px}.pattern-table th:last-child,.pattern-table td:last-child{width:78px}}</style>'
        return PATTERNS_HTML.replace('</head>', layout + '</head>').replace('</body>', WORLD_PICKER_SCRIPT + '</body>')

    @app.get("/api/worlds")
    def worlds() -> list[dict]:
        result = []
        for config in list_worlds(worlds_dir):
            control = None
            try:
                connection = sqlite3.connect(f"file:{config.database_path(worlds_dir).resolve()}?mode=ro", uri=True)
                connection.row_factory = sqlite3.Row
                control_columns = {row[1] for row in connection.execute("PRAGMA table_info(world_control)")}
                fields = "status, closure_note, exploration_rate" if "exploration_rate" in control_columns else "status, closure_note"
                control = connection.execute(f"SELECT {fields} FROM world_control WHERE id=1").fetchone()
                connection.close()
            except sqlite3.OperationalError:
                pass
            control_data = dict(control) if control else None
            result.append(config.__dict__ | {"database": str(config.database_path(worlds_dir)), "world_control": control_data, "active_exploration_rate": control_data.get("exploration_rate") if control_data and control_data.get("exploration_rate") is not None else config.exploration_rate})
        return result

    @app.post("/api/worlds")
    async def new_world(request: Request) -> dict:
        try:
            payload = await request.json()
            if "starvation_grace_minutes" in payload:
                payload["starvation_grace_minutes"] = float(payload["starvation_grace_minutes"])
            config = WorldConfig(**payload)
            config = create_world(worlds_dir, config)
            return config.__dict__ | {"database": str(config.database_path(worlds_dir))}
        except (ValueError, TypeError, FileExistsError) as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.post("/api/worlds/{world}/close")
    async def close_world(world: str, request: Request) -> dict:
        try:
            database_path = selected_database(world)
            payload = await request.json()
            note = str(payload.get("note", "")).strip()
            if not note:
                raise ValueError("A closure note is required.")
            database_connection = ExperimentDatabase(database_path)
            database_connection.request_world_close(note)
            database_connection.connection.close()
            return {"world": world, "status": "closed", "note": note}
        except (ValueError, TypeError) as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.post("/api/worlds/{world}/exploration")
    async def update_exploration(world: str, request: Request) -> dict:
        try:
            payload = await request.json()
            rate = float(payload["rate"])
            database_connection = ExperimentDatabase(selected_database(world))
            if database_connection.is_world_closed():
                raise ValueError("Closed worlds cannot be changed.")
            database_connection.set_exploration_rate(rate)
            database_connection.connection.close()
            return {"world": world, "exploration_rate": rate}
        except (KeyError, ValueError, TypeError) as error:
            raise HTTPException(status_code=400, detail=str(error))

    @app.get("/worlds", response_class=HTMLResponse)
    def worlds_page() -> str:
        return WORLDS_HTML.replace('Generation tree</a><a class="active" href="/worlds">Worlds</a>', 'Generation tree</a><a href="/graphs">Graphs</a><a href="/patterns">Patterns</a><a class="active" href="/worlds">Worlds</a>').replace(
            "Hunger duration (minutes)", "Hunger full → zero (minutes)"
        ).replace(
            "Cold death (minutes)", "Lethal cold → death (minutes)"
        ).replace(
            "</body>", WORLD_DEATH_TIMER_FIELD + WORLD_MODEL_FIELD + WORLD_DETAILS_SCRIPT + WORLD_EXPLORATION_SCRIPT + WORLD_CLOSE_SCRIPT + "</body>"
        )

    @app.get("/sandbox", response_class=HTMLResponse)
    def sandbox_page() -> str:
        return SANDBOX_DASHBOARD_HTML

    @app.get("/sandbox/generations", response_class=HTMLResponse)
    def sandbox_generations_page() -> str:
        return SANDBOX_GENERATIONS_HTML

    @app.get("/sandbox/worlds", response_class=HTMLResponse)
    def sandbox_worlds_page() -> str:
        return SANDBOX_WORLDS_HTML

    @app.get("/sandbox/graphs", response_class=HTMLResponse)
    def sandbox_graphs_page() -> RedirectResponse:
        return RedirectResponse("/sandbox", status_code=307)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the read-only Binians FastAPI dashboard.")
    parser.add_argument("--database", type=Path, default=Path("data/binians.db"))
    parser.add_argument("--world", help="World name created in the Worlds page.")
    parser.add_argument("--worlds-dir", type=Path, default=Path("data/worlds"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    database = args.database
    if args.world:
        database = load_world(args.worlds_dir, args.world).database_path(args.worlds_dir)
    uvicorn.run(create_app(database, args.worlds_dir), host=args.host, port=args.port)


PAGE_STYLE = """
:root{--ink:#1d2a22;--muted:#65736a;--line:#d9e3da;--paper:#f6f8f4;--panel:#fff;--accent:#247244;--accent-soft:#e4f2e8;--amber:#bc791a;--danger:#b7443f}*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:14px ui-monospace,SFMono-Regular,Menlo,monospace;transition:background .35s,color .35s}body.night{--ink:#e8efe9;--muted:#a7b5aa;--line:#34443a;--paper:#101712;--panel:#162019;--accent:#83ce98;--accent-soft:#223d29;--amber:#e5b55b;--danger:#ff9b93}a{color:inherit;text-decoration:none}.shell{max-width:1440px;margin:auto;padding:24px}.nav{display:flex;justify-content:space-between;align-items:center;padding:12px 0 25px;border-bottom:1px solid var(--line)}.brand{font-size:19px;font-weight:700;letter-spacing:-.04em}.brand span{color:var(--accent)}.clock{padding:8px 12px;background:var(--accent-soft);color:var(--accent);font-weight:700;font-variant-numeric:tabular-nums}.links{display:flex;gap:7px}.world-picker{border:1px solid var(--line);background:var(--panel);color:var(--ink);padding:7px 9px;font:inherit;max-width:160px}.links a{padding:8px 11px;color:var(--muted)}.links a.active{background:var(--accent-soft);color:var(--accent);font-weight:700}.eyebrow{color:var(--accent);font-size:11px;letter-spacing:.12em;text-transform:uppercase;margin-bottom:6px}.top{display:flex;justify-content:space-between;gap:16px;align-items:end;padding:27px 0 19px}.top h1{font:700 30px/1.1 Georgia,serif;margin:0}.connection{color:var(--muted);font-size:12px}.panel{border:1px solid var(--line);background:var(--panel);padding:18px;min-width:0}.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}.stat{padding:3px 0 3px 12px;border-left:2px solid var(--accent)}.stat span{color:var(--muted);font-size:12px}.stat b{display:block;font-size:22px;margin-top:5px}.grid{display:grid;grid-template-columns:minmax(0,1.55fr) minmax(260px,.55fr);gap:16px;margin-top:16px}.panel h2{font:700 20px/1.1 Georgia,serif;margin:0}.table-wrap{overflow-x:auto;overflow-y:hidden}table{border-collapse:collapse;min-width:1130px;width:100%;margin-top:14px}th,td{text-align:left;padding:10px 8px;border-bottom:1px solid var(--line);white-space:nowrap}th{color:var(--muted);font-size:12px;font-weight:500}.alive{color:var(--accent);font-weight:700}.dead{color:var(--danger);font-weight:700}.bar{height:6px;background:color-mix(in srgb,var(--line) 55%,transparent);margin-top:5px}.fill{height:100%;background:#5eaf77}.temp{background:#e3ad45}.events{display:grid;gap:12px;margin-top:14px}.event{border-left:2px solid var(--line);padding-left:10px;color:var(--muted)}.event b{color:var(--ink)}.tree-wrap{position:relative;overflow:auto;border:1px solid var(--line);background:var(--panel);min-height:440px}.tree{position:relative;z-index:1;display:flex;gap:60px;padding:28px;min-width:max-content}.tree-col{width:190px;display:grid;align-content:start;gap:12px}.tree-col h2{font:700 17px/1.1 Georgia,serif;margin:0 0 4px;color:var(--muted)}.node{background:var(--panel);border:1px solid var(--line);border-left:3px solid var(--accent);padding:11px 10px;min-height:66px}.node.dead{border-left-color:var(--danger)}.node .name{font-weight:700}.node small{display:block;margin-top:6px;color:var(--muted)}#links{position:absolute;inset:0;width:100%;height:100%;z-index:0;pointer-events:none}.hint{color:var(--muted);margin:13px 0 18px}@media(max-width:860px){.shell{padding:16px}.grid{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}.top{align-items:start;flex-direction:column}.nav{align-items:flex-start;gap:12px;flex-direction:column}}
"""

DASHBOARD_HTML = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Binians · Live experiment</title><style>{PAGE_STYLE}</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/">Binians <span>Lab</span></a><div id="clock" class="clock">World 00:00</div><div class="links"><a class="active" href="/">Live state</a><a href="/tree">Generation tree</a></div></nav><header class="top"><div><div class="eyebrow">Realtime observer · SQLite read-only</div><h1>Binians experiment</h1></div><div id="connection" class="connection">Connecting…</div></header><section class="panel"><h2 id="phase">World state</h2><div class="stats" id="stats" style="margin-top:16px"></div></section><div class="grid"><section class="panel table-wrap"><h2>Population</h2><table><thead><tr><th>Name</th><th>Gen</th><th>State</th><th>Hunger</th><th>Temperature</th><th>Appeal</th><th>Action</th><th>Health points</th><th>Updates</th><th>Meals</th><th>Cave time</th></tr></thead><tbody id="population"></tbody></table></section><aside class="panel"><h2>Recent events</h2><div class="events" id="events"></div></aside></div></main><script>
const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));const bar=(v,k='')=>`<div>${{Number(v).toFixed(3)}}<div class="bar"><div class="fill ${{k}}" style="width:${{Math.max(0,Math.min(100,Number(v)*100))}}%"></div></div></div>`;
function worldClock(s){{const minutes=Math.floor((s%5400)*24/90);return `${{String(Math.floor(minutes/60)).padStart(2,'0')}}:${{String(minutes%60).padStart(2,'0')}}`}}function render(d){{const w=d.world;if(!w)return;document.body.classList.toggle('night',!w.is_day);clock.textContent=`World ${{worldClock(w.world_seconds)}}`;connection.textContent=`Run ${{d.run.id}} · ${{d.run.status}} · refreshed ${{new Date().toLocaleTimeString()}}`;phase.textContent=w.is_day?'DAY · temperature stable outside':'NIGHT · cold outside';stats.innerHTML=[['Elapsed',`${{Math.floor(w.world_seconds/60)}}m ${{Math.floor(w.world_seconds%60)}}s`],['Alive',w.alive_count],['Days / nights',`${{w.day_count}} / ${{w.night_count}}`],['Births / deaths',`${{w.total_births}} / ${{w.total_deaths}}`]].map(x=>`<div class="stat"><span>${{x[0]}}</span><b>${{x[1]}}</b></div>`).join('');population.innerHTML=d.binnians.map(b=>`<tr><td>${{esc(b.name)}}</td><td>${{b.generation}}</td><td class="${{b.alive?'alive':'dead'}}">${{b.alive?'alive':'dead'}}${{b.sheltered?' · sheltered':''}}</td><td>${{bar(b.hunger)}}</td><td>${{bar(b.temperature,'temp')}}</td><td>${{Number(b.mate_appeal).toFixed(3)}}</td><td>${{esc(b.last_action)}}</td><td>${{d.has_learning?Number(b.health_points).toFixed(2):'—'}}</td><td>${{d.has_learning?b.learning_updates:'—'}}</td><td>${{b.ate_count}}</td><td>${{Math.floor(b.cave_seconds)}}s</td></tr>`).join('');events.innerHTML=d.events.map(e=>`<div class="event"><b>${{esc(e.event_type)}}</b> · ${{esc(e.binian_name||'world')}}<br>${{Math.floor(e.world_seconds)}}s</div>`).join('')||'<span class="connection">No events yet.</span>'}}async function refresh(){{try{{const r=await fetch('/api/state');if(!r.ok)throw new Error((await r.json()).detail);render(await r.json())}}catch(e){{connection.textContent=e.message}}}}refresh();setInterval(refresh,1000);</script></body></html>"""

TREE_HTML = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Binians · Generation tree</title><style>{PAGE_STYLE}</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/">Binians <span>Lab</span></a><div id="clock" class="clock">World 00:00</div><div class="links"><a href="/">Live state</a><a class="active" href="/tree">Generation tree</a></div></nav><header class="top"><div><div class="eyebrow">Lineage observer · SQLite read-only</div><h1>Generation tree</h1></div><div id="connection" class="connection">Connecting…</div></header><p class="hint">Each card represents a Binian. Lines connect recorded parents to their child; the view updates as new births occur.</p><section class="tree-wrap" id="treewrap"><svg id="links"></svg><div class="tree" id="tree"></div></section></main><script>
const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));function worldClock(s){{const minutes=Math.floor((s%5400)*24/90);return `${{String(Math.floor(minutes/60)).padStart(2,'0')}}:${{String(minutes%60).padStart(2,'0')}}`}}function lines(){{const wrap=treewrap.getBoundingClientRect();links.innerHTML='';document.querySelectorAll('.node[data-parent-a]').forEach(child=>{{for(const p of [child.dataset.parentA,child.dataset.parentB]){{const parent=document.querySelector(`.node[data-name="${{CSS.escape(p)}}"]`);if(!parent)continue;const a=parent.getBoundingClientRect(),b=child.getBoundingClientRect();const x1=a.right-wrap.left,y1=a.top+a.height/2-wrap.top,x2=b.left-wrap.left,y2=b.top+b.height/2-wrap.top;links.insertAdjacentHTML('beforeend',`<path d="M ${{x1}} ${{y1}} C ${{x1+28}} ${{y1}}, ${{x2-28}} ${{y2}}, ${{x2}} ${{y2}}" fill="none" stroke="#9eb9a4" stroke-width="1.5"/>`)}}}})}}function render(d){{document.body.classList.toggle('night',!d.world.is_day);clock.textContent=`World ${{worldClock(d.world.world_seconds)}}`;connection.textContent=`Run ${{d.run.id}} · ${{d.run.status}} · refreshed ${{new Date().toLocaleTimeString()}}`;const groups={{}};d.binnians.forEach(b=>(groups[b.generation]??=[]).push(b));tree.innerHTML=Object.keys(groups).sort((a,b)=>Number(a)-Number(b)).map(g=>`<section class="tree-col"><h2>Generation ${{g}}</h2>${{groups[g].map(b=>`<article class="node ${{b.alive?'':'dead'}}" data-name="${{esc(b.name)}}" data-parent-a="${{esc(b.first_parent||'')}}" data-parent-b="${{esc(b.second_parent||'')}}"><div class="name">${{esc(b.name)}}</div><small>${{b.alive?'alive':'dead'}} · hp ${{d.has_learning?Number(b.health_points).toFixed(2):'—'}}</small>${{b.first_parent?`<small>${{esc(b.first_parent)}} + ${{esc(b.second_parent)}}</small>`:''}}</article>`).join('')}}</section>`).join('');requestAnimationFrame(lines)}}async function refresh(){{try{{const r=await fetch('/api/state');if(!r.ok)throw new Error((await r.json()).detail);render(await r.json())}}catch(e){{connection.textContent=e.message}}}}addEventListener('resize',lines);refresh();setInterval(refresh,1000);</script></body></html>"""


WORLDS_HTML = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Binians · Worlds</title><style>{PAGE_STYLE}.world-grid{{display:grid;grid-template-columns:minmax(0,1fr) minmax(280px,.8fr);gap:16px}}form{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:16px}}label{{display:grid;gap:6px;color:var(--muted);font-size:12px}}input{{width:100%;padding:10px;border:1px solid var(--line);background:var(--paper);color:var(--ink);font:inherit}}button{{grid-column:span 2;background:var(--accent);color:#fff;border:0;padding:11px;font:inherit;font-weight:700;cursor:pointer}}.world-list{{display:grid;gap:10px;margin-top:16px}}.world{{border-left:3px solid var(--accent);padding:10px;background:var(--accent-soft)}}.world b{{display:block;color:var(--ink)}}.notice{{margin-top:12px;color:var(--muted)}}@media(max-width:780px){{.world-grid,form{{grid-template-columns:1fr}}button{{grid-column:auto}}}}</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/">Binians <span>Lab</span></a><div class="links"><a href="/">Live state</a><a href="/tree">Generation tree</a><a class="active" href="/worlds">Worlds</a></div></nav><header class="top"><div><div class="eyebrow">Immutable experiment setup</div><h1>Create a world</h1></div><div id="message" class="connection">World names cannot be changed.</div></header><div class="world-grid"><section class="panel"><h2>World parameters</h2><form id="form"><label>World name<input name="name" required pattern="[a-z][a-z0-9-]{{2,31}}" placeholder="harsh-winter"></label><label>Initial population<input name="initial_population" type="number" min="2" value="10"></label><label>Day length (minutes)<input name="day_minutes" type="number" min="1" value="60"></label><label>Night length (minutes)<input name="night_minutes" type="number" min="1" value="30"></label><label>Lifespan (world days)<input name="lifespan_days" type="number" min="1" value="4"></label><label>Hunger duration (minutes)<input name="hunger_minutes" type="number" min="1" value="45"></label><label>Cold death (minutes)<input name="cold_death_minutes" type="number" min="1" value="10"></label><label>Mate appeal (hours)<input name="mate_appeal_hours" type="number" min="0.1" step="0.1" value="2"></label><label>Learning rate<input name="learning_rate" type="number" min="0.0001" step="0.0001" value="0.015"></label><label>Exploration rate<input name="exploration_rate" type="number" min="0" max="1" step="0.01" value="0.10"></label><label>Random seed (optional)<input name="seed" type="number" placeholder="random"></label><button>Create immutable world</button></form></section><aside class="panel"><h2>Available worlds</h2><div class="notice">The current running simulator remains the legacy/default world and is not changed.</div><div class="world-list" id="worlds"></div></aside></div></main><script>const numberFields=['initial_population','day_minutes','night_minutes','lifespan_days','hunger_minutes','cold_death_minutes','mate_appeal_hours','learning_rate','exploration_rate'];async function load(){{const r=await fetch('/api/worlds');const worlds=await r.json();document.querySelector('#worlds').innerHTML=worlds.map(w=>`<div class="world"><b>${{w.name}}</b><small>${{w.day_minutes}}m day · ${{w.night_minutes}}m night · database: ${{w.name}}.db</small></div>`).join('')||'<span class="notice">No named worlds created yet.</span>'}}form.onsubmit=async e=>{{e.preventDefault();const fd=new FormData(form),data={{}};for(const [k,v] of fd) data[k]=numberFields.includes(k)?Number(v):v;if(!data.seed)data.seed=null;const r=await fetch('/api/worlds',{{method:'POST',headers:{{'Content-Type':'application/json'}},body:JSON.stringify(data)}});const out=await r.json();message.textContent=r.ok?`Created ${{out.name}}. Start it with: python3 -m binians --world ${{out.name}}`:(out.detail||'Could not create world');if(r.ok){{form.reset();load()}}}};load();</script></body></html>"""

GRAPHS_HTML = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Binians · Graphs</title><style>{PAGE_STYLE}.charts{{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}}.chart{{min-height:255px}}.bars{{display:grid;gap:12px;margin-top:20px}}.bar-row{{display:grid;grid-template-columns:100px 1fr 52px;gap:9px;align-items:center}}.bar-row i{{display:block;height:18px;background:var(--accent)}}.line{{width:100%;height:180px;margin-top:18px;overflow:visible}}.line path{{fill:none;stroke:var(--accent);stroke-width:3}}.line .axis{{stroke:var(--line);stroke-width:1}}@media(max-width:860px){{.charts{{grid-template-columns:1fr}}}}</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/">Binians <span>Lab</span></a><div class="links"><a href="/">Live state</a><a href="/tree">Generation tree</a><a class="active" href="/graphs">Graphs</a><a href="/worlds">Worlds</a></div></nav><header class="top"><div><div class="eyebrow">Run analysis</div><h1>World graphs</h1></div><div id="connection" class="connection">Connecting…</div></header><div class="charts"><section class="panel chart"><h2>Total population</h2><svg class="line" id="population" viewBox="0 0 600 180" preserveAspectRatio="none"></svg></section><section class="panel chart"><h2>Deaths by cause</h2><div id="causes" class="bars"></div></section><section class="panel chart"><h2>Life expectancy by generation</h2><div id="expectancy" class="bars"></div></section><section class="panel chart"><h2>Binnians by generation</h2><div id="generations" class="bars"></div></section></div></main><script>function bars(id,items,suffix=''){{const max=Math.max(1,...items.map(x=>x.value));document.querySelector(id).innerHTML=items.length?items.map(x=>`<div class="bar-row"><span>${{x.label}}</span><i style="width:${{100*x.value/max}}%"></i><b>${{Number(x.value).toFixed(0)}}${{suffix}}</b></div>`).join(''):'<span class="connection">No data yet.</span>'}}function render(d){{connection.textContent=`Refreshed ${{new Date().toLocaleTimeString()}}`;bars('#causes',d.causes);bars('#expectancy',d.expectancy,'s');bars('#generations',d.generations);const points=d.population;if(!points.length){{population.innerHTML='';return}}const maxX=Math.max(1,...points.map(p=>p.x)),maxY=Math.max(1,...points.map(p=>p.y));const path=points.map((p,i)=>`${{i?'L':'M'}} ${{p.x/maxX*580+10}} ${{170-p.y/maxY*150}}`).join(' ');population.innerHTML=`<path class="axis" d="M 10 170 L 590 170"/><path d="${{path}}"/>`}}async function refresh(){{try{{const r=await fetch('/api/graphs');if(!r.ok)throw new Error((await r.json()).detail);render(await r.json())}}catch(e){{connection.textContent=e.message}}}}refresh();setInterval(refresh,3000);</script></body></html>"""

PATTERNS_HTML = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Binians · Patterns</title><style>{PAGE_STYLE}.pattern-table{{max-width:920px}}.pattern{{font-size:16px;font-weight:700;color:var(--accent)}}</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/">Binians <span>Lab</span></a><div class="links"><a href="/">Live state</a><a href="/tree">Generation tree</a><a href="/graphs">Graphs</a><a class="active" href="/patterns">Patterns</a><a href="/worlds">Worlds</a></div></nav><header class="top"><div><div class="eyebrow">Behaviour analysis</div><h1>Decision patterns</h1></div><div id="connection" class="connection">Connecting…</div></header><section class="panel pattern-table"><h2>Most common action transitions</h2><p class="hint">Repeated identical actions are compressed first. This exposes transitions such as cave → leave_cave → eat.</p><table><thead><tr><th>#</th><th>Pattern</th><th>Occurrences</th></tr></thead><tbody id="patterns"></tbody></table></section></main><script>const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({{'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}}[c]));function render(data){{connection.textContent=`${{data.observed_actions}} decisions recorded · refreshed ${{new Date().toLocaleTimeString()}}`;patterns.innerHTML=data.patterns.length?data.patterns.map((row,index)=>`<tr><td>${{index+1}}</td><td class="pattern">${{esc(row.pattern)}}</td><td>${{row.count}}</td></tr>`).join(''):'<tr><td colspan="3" class="connection">No action history yet. Start a world with the updated simulator to collect patterns.</td></tr>'}}async function refresh(){{try{{const response=await fetch('/api/patterns');if(!response.ok)throw new Error((await response.json()).detail);render(await response.json())}}catch(error){{connection.textContent=error.message}}}}refresh();setInterval(refresh,3000);</script></body></html>"""

CHARTS_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Binians · Graphs</title><style>""" + PAGE_STYLE + """.chart-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.chart-card{min-height:340px}.chart-card h2{margin-bottom:15px}.chart-card canvas{max-height:260px}@media(max-width:860px){.chart-grid{grid-template-columns:1fr}}</style><script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.7/dist/chart.umd.min.js"></script></head><body><main class="shell"><nav class="nav"><a class="brand" href="/">Binians <span>Lab</span></a><div class="links"><a href="/">Live state</a><a href="/tree">Generation tree</a><a class="active" href="/graphs">Graphs</a><a href="/patterns">Patterns</a><a href="/worlds">Worlds</a></div></nav><header class="top"><div><div class="eyebrow">Run analysis</div><h1>World graphs</h1></div><div id="connection" class="connection">Loading charts…</div></header><div class="chart-grid"><section class="panel chart-card"><h2>Total population</h2><canvas id="population"></canvas></section><section class="panel chart-card"><h2>Deaths by cause</h2><canvas id="causes"></canvas></section><section class="panel chart-card"><h2>Life expectancy by generation</h2><canvas id="expectancy"></canvas></section><section class="panel chart-card"><h2>All Binnians by generation</h2><canvas id="generations"></canvas></section><section class="panel chart-card"><h2>Current population by generation</h2><canvas id="current-generations"></canvas></section><section class="panel chart-card"><h2>Survival intelligence by generation</h2><p class="hint">Lifespan 40% · survival 25% · feeding 20% · learned health 15%.</p><canvas id="intelligence"></canvas></section></div></main><script>
const palette=['#247244','#d88b27','#557aaf','#9565ac','#c84d4b','#4c9b9b'];const charts={};
function chart(id,type,labels,values,label){const colors=labels.map((_,i)=>palette[i%palette.length]);const data={labels,datasets:[{label,data:values,backgroundColor:type==='line'?'rgba(36,114,68,.16)':colors,borderColor:type==='line'?'#247244':colors,borderWidth:2,fill:type==='line',tension:.32}]};if(!charts[id]){charts[id]=new Chart(document.getElementById(id),{type,data,options:{responsive:true,maintainAspectRatio:false,plugins:{legend:{display:type!=='bar',position:'bottom',labels:{boxWidth:12}},tooltip:{callbacks:{label:c=>`${c.label||label}: ${Number(c.raw).toFixed(id==='expectancy'||id==='intelligence'?2:0)}${id==='expectancy'?' world days':id==='intelligence'?'%':''}`}}},scales:type==='doughnut'?{}:{x:{grid:{display:false}},y:{beginAtZero:true,grid:{color:'rgba(101,115,106,.15)'}}}}})}else{charts[id].data=data;charts[id].update()}}
function render(d){connection.textContent=`Refreshed ${new Date().toLocaleTimeString()}`;chart('population','line',d.population.map(p=>`${Math.floor(p.x/60)}m`),d.population.map(p=>p.y),'Population');chart('causes','doughnut',d.causes.map(x=>x.label),d.causes.map(x=>x.value),'Deaths');chart('expectancy','doughnut',d.expectancy.map(x=>`Gen ${x.label}`),d.expectancy.map(x=>x.value/d.world_cycle_seconds),'Life expectancy');chart('generations','doughnut',d.generations.map(x=>`Gen ${x.label}`),d.generations.map(x=>x.value),'All Binnians');chart('current-generations','bar',d.current_generations.map(x=>`Gen ${x.label}`),d.current_generations.map(x=>x.value),'Current population');chart('intelligence','doughnut',d.intelligence.map(x=>`Gen ${x.label}`),d.intelligence.map(x=>x.value),'Intelligence')}
async function refresh(){try{const response=await fetch('/api/graphs');if(!response.ok)throw new Error((await response.json()).detail);render(await response.json())}catch(error){connection.textContent=error.message}}refresh();setInterval(refresh,3000);
</script></body></html>"""

SANDBOX_SHARED_SCRIPT = r"""
<script>
let sandboxWorld=localStorage.getItem('binians_sandbox_world')||'';
const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const meter=v=>`<div>${Number(v).toFixed(3)}<div class="bar"><div class="fill" style="width:${Math.max(0,Math.min(100,Number(v)*100))}%"></div></div></div>`;
async function sandboxData(){const r=await fetch(`/api/sandbox/state?world=${encodeURIComponent(sandboxWorld)}`);if(!r.ok)throw new Error((await r.json()).detail);return r.json()}
async function installSandboxPicker(){const picker=document.querySelector('#sandbox-picker');const worlds=await fetch('/api/sandbox/worlds').then(r=>r.json());picker.innerHTML=worlds.map(w=>`<option value="${esc(w.name)}">${esc(w.name)}</option>`).join('');if(!sandboxWorld&&worlds.length)sandboxWorld=worlds[0].name;picker.value=sandboxWorld;picker.onchange=()=>{sandboxWorld=picker.value;localStorage.setItem('binians_sandbox_world',sandboxWorld);location.reload()};}
</script>
"""

SANDBOX_DASHBOARD_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Binnians Sandbox</title><style>""" + PAGE_STYLE + """</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/sandbox">Binnians <span>Sandbox</span></a><div class="links"><a href="/">Real simulation</a><a class="active" href="/sandbox">Shared brain</a><a href="/sandbox/generations">Cohorts</a><a href="/sandbox/worlds">Sandbox worlds</a></div></nav><header class="top"><div><div class="eyebrow">Shared-brain experiment · SQLite read-only</div><h1>Sandbox simulation</h1></div><div id="connection" class="connection">Loading…</div></header><section class="panel"><h2 id="heading">Shared brain</h2><p class="hint">Every Binian updates the same weights and biases. At each cohort checkpoint, one survivor is enough to continue training into the next generation.</p><label style="max-width:320px">Sandbox world<select id="sandbox-picker" class="world-picker"></select></label><div class="stats" id="stats" style="margin-top:16px"></div></section><div class="grid"><section class="panel table-wrap"><h2>Current cohort</h2><table style="min-width:850px"><thead><tr><th>Name</th><th>Gen</th><th>State</th><th>Hunger</th><th>Temperature</th><th>Action</th><th>Health points</th><th>Meals</th></tr></thead><tbody id="population"></tbody></table></section><aside class="panel"><h2>Recent events</h2><div id="events" class="events"></div></aside></div></main>""" + SANDBOX_SHARED_SCRIPT + r"""<script>
function render(d){const w=d.world,s=d.sandbox||{};document.body.classList.toggle('night',!w.is_day);connection.textContent=`${d.world_name} · ${d.model_name} · refreshed ${new Date().toLocaleTimeString()}`;heading.textContent=s.ended?'SANDBOX ENDED — all Binnians died before the checkpoint':`Generation ${s.generation||1} · one shared brain`;const elapsed=Math.max(0,w.world_seconds-(s.generation_started_at||0)),remaining=Math.max(0,(s.checkpoint_seconds||0)-elapsed);stats.innerHTML=[['Generation',s.generation||1],['Alive',w.alive_count],['Checkpoint remaining',`${Math.floor(remaining/3600)}h ${Math.floor(remaining%3600/60)}m`],['Elapsed (world days)',`${(w.world_seconds/d.clock_cycle_seconds).toFixed(2)} days`]].map(x=>`<div class="stat"><span>${x[0]}</span><b>${x[1]}</b></div>`).join('');population.innerHTML=d.binnians.map(b=>`<tr><td>${esc(b.name)}</td><td>${b.generation}</td><td class="${b.alive?'alive':'dead'}">${b.alive?'alive':'dead'}${b.sheltered?' · sheltered':''}</td><td>${meter(b.hunger)}</td><td>${meter(b.temperature)}</td><td>${esc(b.last_action)}</td><td>${Number(b.health_points).toFixed(2)}</td><td>${b.ate_count}</td></tr>`).join('');events.innerHTML=d.events.map(e=>`<div class="event"><b>${esc(e.event_type)}</b> · ${esc(e.binian_name||'world')}<br>${Math.floor(e.world_seconds)}s</div>`).join('')||'<span class="connection">No events yet.</span>'}
async function refresh(){try{if(!sandboxWorld)return;render(await sandboxData())}catch(e){connection.textContent=e.message}}installSandboxPicker().then(refresh);setInterval(refresh,1000);
</script></body></html>"""

SANDBOX_GENERATIONS_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sandbox cohorts</title><style>""" + PAGE_STYLE + """</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/sandbox">Binnians <span>Sandbox</span></a><div class="links"><a href="/">Real simulation</a><a href="/sandbox">Shared brain</a><a class="active" href="/sandbox/generations">Cohorts</a><a href="/sandbox/worlds">Sandbox worlds</a></div></nav><header class="top"><div><div class="eyebrow">Shared-brain history</div><h1>Sandbox cohorts</h1></div><div id="connection" class="connection">Loading…</div></header><section class="panel"><label style="max-width:320px">Sandbox world<select id="sandbox-picker" class="world-picker"></select></label><div id="cohorts" class="events" style="margin-top:20px"></div></section></main>""" + SANDBOX_SHARED_SCRIPT + r"""<script>
function render(d){connection.textContent=`${d.world_name} · ${d.model_name} · refreshed ${new Date().toLocaleTimeString()}`;const groups={};d.binnians.forEach(b=>(groups[b.generation]??=[]).push(b));cohorts.innerHTML=Object.entries(groups).sort((a,b)=>Number(a[0])-Number(b[0])).map(([gen,items])=>{const alive=items.filter(x=>x.alive).length;const completed=items.filter(x=>x.death_cause==='generation_complete').length;return `<article class="event"><b>Generation ${gen}</b><br>${items.length} born · ${alive} alive · ${completed} passed checkpoint<br><small>All members used the same brain; the next cohort inherits its current weights and biases.</small></article>`}).join('')||'<span class="connection">No cohort has been recorded yet.</span>'}async function refresh(){try{if(sandboxWorld)render(await sandboxData())}catch(e){connection.textContent=e.message}}installSandboxPicker().then(refresh);setInterval(refresh,2000);
</script></body></html>"""

SANDBOX_WORLDS_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sandbox worlds</title><style>""" + PAGE_STYLE + """form{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px;margin-top:16px}label{display:grid;gap:6px;color:var(--muted);font-size:12px}input,select{width:100%;padding:10px;border:1px solid var(--line);background:var(--paper);color:var(--ink);font:inherit}button{grid-column:span 2;background:var(--accent);color:#fff;border:0;padding:11px;font:inherit;font-weight:700;cursor:pointer}.world{border-left:3px solid var(--accent);padding:10px;background:var(--accent-soft);margin-top:10px}.world b{display:block}@media(max-width:780px){form{grid-template-columns:1fr}button{grid-column:auto}}</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/sandbox">Binnians <span>Sandbox</span></a><div class="links"><a href="/">Real simulation</a><a href="/sandbox">Shared brain</a><a class="active" href="/sandbox/worlds">Sandbox worlds</a></div></nav><header class="top"><div><div class="eyebrow">Separate shared-brain setup</div><h1>Create a sandbox world</h1></div><div id="message" class="connection">Databases are named with the _sandbox- prefix.</div></header><div class="grid" style="grid-template-columns:minmax(0,1.3fr) minmax(280px,.7fr)"><section class="panel"><h2>World parameters</h2><p class="hint">No mating or generations occur here. The one shared brain continues learning while Binnians are added manually or automatically.</p><form id="form"><label>World name<input name="name" required pattern="[a-z][a-z0-9-]{2,31}" placeholder="shared-brain-test"></label><label>Neural model<select name="model_id"><option value="binnion_V1.0">Binnion V1.0 — original</option><option value="binnion_V2.0">Binnion V2.0 — hunger-aware meals</option><option value="binnion_V3.0">Binnion V3.0 — penalize sheltered eating</option></select></label><label>Initial population<input name="initial_population" type="number" min="2" value="10"></label><label>Auto-add when alive is at or below<input name="replenish_at" type="number" min="0" value="2"></label><label>Auto-add count<input name="replenish_count" type="number" min="1" value="10"></label><label>Day length (minutes)<input name="day_minutes" type="number" min="1" value="60"></label><label>Night length (minutes)<input name="night_minutes" type="number" min="1" value="30"></label><label>Lifespan (world days)<input name="lifespan_days" type="number" min="1" value="4"></label><label>Hunger full → zero (minutes)<input name="hunger_minutes" type="number" min="1" value="45"></label><label>Hunger zero → death (minutes)<input name="starvation_grace_minutes" type="number" min="0.1" step="0.1" value="5"></label><label>Lethal cold → death (minutes)<input name="cold_death_minutes" type="number" min="1" value="10"></label><label>Learning rate<input name="learning_rate" type="number" min="0.0001" step="0.0001" value="0.015"></label><label>Exploration rate<input name="exploration_rate" type="number" min="0" max="1" step="0.01" value="0.10"></label><label>Random seed (optional)<input name="seed" type="number" placeholder="random"></label><button>Create sandbox world</button></form></section><aside class="panel"><h2>Sandbox worlds</h2><div id="worlds"></div></aside></div></main><script>
const fields=['initial_population','replenish_at','replenish_count','day_minutes','night_minutes','lifespan_days','hunger_minutes','starvation_grace_minutes','cold_death_minutes','learning_rate','exploration_rate'];
async function load(){const worlds=await fetch('/api/sandbox/worlds').then(r=>r.json());document.querySelector('#worlds').innerHTML=worlds.map(w=>`<div class="world"><b>${w.name}</b><small>${w.model_id} · auto-add ${w.replenish_count} at ${w.replenish_at}<br>database: _sandbox-${w.name}.db</small></div>`).join('')||'<span class="connection">No sandbox worlds created yet.</span>'}
form.onsubmit=async e=>{e.preventDefault();const data={};for(const [key,value] of new FormData(form))data[key]=fields.includes(key)?Number(value):value;if(!data.seed)data.seed=null;const r=await fetch('/api/sandbox/worlds',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(data)}),out=await r.json();message.textContent=r.ok?`Created ${out.name}. Start it with: python3 -m binians.sandbox --world ${out.name}`:(out.detail||'Could not create sandbox world');if(r.ok){form.reset();load()}};load();
</script></body></html>"""

SANDBOX_DASHBOARD_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Binnians Sandbox</title><style>""" + PAGE_STYLE + """.controls{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;margin-top:16px}.controls input{width:110px;padding:8px;border:1px solid var(--line);background:var(--paper);color:var(--ink);font:inherit}.controls button{margin-left:7px;padding:8px 10px;border:0;background:var(--accent);color:#fff;font:inherit;font-weight:700;cursor:pointer}@media(max-width:700px){.controls{grid-template-columns:1fr}}</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/sandbox">Binnians <span>Sandbox</span></a><div class="links"><a href="/">Real simulation</a><a class="active" href="/sandbox">Shared brain</a><a href="/sandbox/worlds">Sandbox worlds</a></div></nav><header class="top"><div><div class="eyebrow">Continuous shared-brain experiment</div><h1>Sandbox simulation</h1></div><div id="connection" class="connection">Loading…</div></header><section class="panel"><h2>One shared brain</h2><p class="hint">Every living Binian trains the same weights and biases. There are no generations and no mating. Death from starvation or cold teaches the one shared brain; old age does not add a penalty.</p><label style="max-width:320px">Sandbox world<select id="sandbox-picker" class="world-picker"></select></label><div class="stats" id="stats" style="margin-top:16px"></div><div class="controls"><div><b>Add Binnians</b><br><small class="connection">Queue any number; the running simulator adds them within one second.</small><br><input id="add-count" type="number" min="1" max="100000" value="10"><button id="add-button">Add</button></div><div><b>Exploration rate</b><br><small class="connection">0 uses learned weights only; 0.10 means 10% random decisions.</small><br><input id="exploration" type="number" min="0" max="1" step="0.01"><button id="exploration-button">Apply</button></div><div><b>Save shared brain</b><br><small class="connection">Replace this model’s Sandbox starting weights and biases with the current shared brain.</small><br><button id="save-brain-button" style="margin:8px 0 0">Save brain</button></div></div><div id="control-message" class="connection" style="margin-top:12px"></div></section><div class="grid"><section class="panel table-wrap"><h2>Population</h2><table style="min-width:760px"><thead><tr><th>Name</th><th>State</th><th>Hunger</th><th>Temperature</th><th>Action</th><th>Health points</th><th>Meals</th></tr></thead><tbody id="population"></tbody></table></section><aside class="panel"><h2>Recent events</h2><div id="events" class="events"></div></aside></div></main><script>
let sandboxWorld=localStorage.getItem('binians_sandbox_world')||'';const esc=s=>String(s??'—').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const meter=v=>`<div>${Number(v).toFixed(3)}<div class="bar"><div class="fill" style="width:${Math.max(0,Math.min(100,Number(v)*100))}%"></div></div></div>`;
async function data(){const r=await fetch(`/api/sandbox/state?world=${encodeURIComponent(sandboxWorld)}`);if(!r.ok)throw new Error((await r.json()).detail);return r.json()}async function picker(){const p=document.querySelector('#sandbox-picker'),worlds=await fetch('/api/sandbox/worlds').then(r=>r.json());p.innerHTML=worlds.map(w=>`<option value="${esc(w.name)}">${esc(w.name)}</option>`).join('');if(!sandboxWorld&&worlds.length)sandboxWorld=worlds[0].name;p.value=sandboxWorld;p.onchange=()=>{sandboxWorld=p.value;localStorage.setItem('binians_sandbox_world',sandboxWorld);location.reload()}}
function render(d){const w=d.world,s=d.sandbox;document.body.classList.toggle('night',!w.is_day);connection.textContent=`${d.world_name} · ${d.model_name} · refreshed ${new Date().toLocaleTimeString()}`;stats.innerHTML=[['Alive',w.alive_count],['Total born',w.total_births],['Auto add',`${s.replenish_count} when ${s.replenish_at} or fewer alive`],['Elapsed (world days)',`${(w.world_seconds/d.clock_cycle_seconds).toFixed(2)} days`]].map(x=>`<div class="stat"><span>${x[0]}</span><b>${x[1]}</b></div>`).join('');if(document.activeElement!==exploration)exploration.value=s.exploration_rate;population.innerHTML=d.binnians.map(b=>`<tr><td>${esc(b.name)}</td><td class="${b.alive?'alive':'dead'}">${b.alive?'alive':'dead'}${b.sheltered?' · sheltered':''}</td><td>${meter(b.hunger)}</td><td>${meter(b.temperature)}</td><td>${esc(b.last_action)}</td><td>${Number(b.health_points).toFixed(2)}</td><td>${b.ate_count}</td></tr>`).join('');events.innerHTML=d.events.map(e=>`<div class="event"><b>${esc(e.event_type)}</b> · ${esc(e.binian_name||'world')}<br>${Math.floor(e.world_seconds)}s</div>`).join('')||'<span class="connection">No events yet.</span>'}
async function refresh(){try{if(sandboxWorld)render(await data())}catch(e){connection.textContent=e.message}}add-button.onclick=async()=>{const count=Number(add-count.value),r=await fetch(`/api/sandbox/worlds/${encodeURIComponent(sandboxWorld)}/population`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({count})}),out=await r.json();control-message.textContent=r.ok?`${out.queued} Binnians queued.`:out.detail};exploration-button.onclick=async()=>{const rate=Number(exploration.value),r=await fetch(`/api/sandbox/worlds/${encodeURIComponent(sandboxWorld)}/exploration`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({rate})}),out=await r.json();control-message.textContent=r.ok?`Exploration rate set to ${out.exploration_rate}.`:out.detail};save-brain-button.onclick=async()=>{if(!confirm('Replace this model’s saved Sandbox weights and biases with the current shared brain?'))return;const r=await fetch(`/api/sandbox/worlds/${encodeURIComponent(sandboxWorld)}/save-brain`,{method:'POST'}),out=await r.json();control-message.textContent=r.ok?`Saved as the new ${out.model_id} Sandbox baseline. It is used by newly started Sandbox runs.`:out.detail};picker().then(refresh);setInterval(refresh,1000);
</script></body></html>"""

WORLD_PAGE_LOADER = """<style>#world-loader{position:fixed;inset:0;z-index:9999;display:flex;align-items:center;justify-content:center;gap:11px;background:var(--paper);color:var(--ink);font:14px ui-monospace,SFMono-Regular,Menlo,monospace}.world-spinner{width:18px;height:18px;border:2px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:world-spin .7s linear infinite}#world-loader.hidden{display:none}@keyframes world-spin{to{transform:rotate(360deg)}}</style><div id="world-loader" role="status" aria-live="polite"><span class="world-spinner"></span>Loading selected world…</div><script>(()=>{const saved=document.cookie.split('; ').find(row=>row.startsWith('binians_world='))?.split('=').slice(1).join('')||'';window.__biniansSelectedWorld=new URLSearchParams(location.search).get('world')||decodeURIComponent(saved);const fetchBase=window.fetch.bind(window);window.fetch=(url,options)=>fetchBase((url==='/api/state'||url==='/api/graphs'||url==='/api/patterns')?`${url}${window.__biniansSelectedWorld?`?world=${encodeURIComponent(window.__biniansSelectedWorld)}`:''}`:url,options);addEventListener('load',()=>{if(!document.querySelector('#connection'))document.querySelector('#world-loader')?.classList.add('hidden')})})();</script>"""
WORLD_PAGE_LOADER = WORLD_PAGE_LOADER.replace('})})();</script>', '});setTimeout(()=>document.querySelector("#world-loader")?.classList.add("hidden"),2500)})();</script>')

DASHBOARD_HTML = DASHBOARD_HTML.replace('<th>Updates</th>', '').replace('<th>Cave time</th>', '').replace("<td>${d.has_learning?b.learning_updates:'—'}</td>", '').replace('<td>${Math.floor(b.cave_seconds)}s</td>', '').replace('<body>', '<body>' + WORLD_PAGE_LOADER, 1)
TREE_HTML = TREE_HTML.replace('<body>', '<body>' + WORLD_PAGE_LOADER, 1)
WORLDS_HTML = WORLDS_HTML.replace('<body>', '<body>' + WORLD_PAGE_LOADER, 1)
PATTERNS_HTML = PATTERNS_HTML.replace('<body>', '<body>' + WORLD_PAGE_LOADER, 1)
GRAPHS_HTML = GRAPHS_HTML.replace('<body>', '<body>' + WORLD_PAGE_LOADER, 1)
CHARTS_HTML = CHARTS_HTML.replace('<body>', '<body>' + WORLD_PAGE_LOADER, 1)
CHARTS_HTML = CHARTS_HTML.replace('.chart-card{min-height:340px}', '.chart-card{min-height:340px;overflow:hidden}')

LEGACY_PIE_SCRIPT = """<script>
function legacyPie(id,items,suffix){const target=document.querySelector('#'+id);if(!items.length){target.innerHTML='<span class="connection">No data yet.</span>';return}const colors=['#247244','#d88b27','#557aaf','#9565ac','#c84d4b'];const total=items.reduce((sum,item)=>sum+item.value,0);let angle=-Math.PI/2;const arcs=items.map((item,index)=>{const next=angle+item.value/total*Math.PI*2,x1=120+90*Math.cos(angle),y1=120+90*Math.sin(angle),x2=120+90*Math.cos(next),y2=120+90*Math.sin(next),large=next-angle>Math.PI?1:0;const arc=`<path d="M120 120 L${x1} ${y1} A90 90 0 ${large} 1 ${x2} ${y2} Z" fill="${colors[index%colors.length]}"/>`;angle=next;return arc}).join('');target.innerHTML=`<div style="display:flex;align-items:center;justify-content:center;gap:20px;height:260px"><svg viewBox="0 0 240 240" style="width:205px;max-width:55%">${arcs}<circle cx="120" cy="120" r="44" fill="var(--panel)"/><text x="120" y="126" text-anchor="middle" fill="var(--ink)" font-size="22" font-weight="700">${Number(total).toFixed(suffix?2:0)}</text></svg><div style="display:grid;gap:10px">${items.map((item,index)=>`<span><i style="display:inline-block;width:11px;height:11px;background:${colors[index%colors.length]};margin-right:7px"></i>${item.label}: <b>${Number(item.value).toFixed(suffix?2:0)}${suffix}</b></span>`).join('')}</div></div>`}
</script>"""

WORLD_PICKER_SCRIPT = """<script>
const savedWorld=document.cookie.split('; ').find(row=>row.startsWith('binians_world='))?.split('=').slice(1).join('')||'';
let selectedWorld=new URLSearchParams(location.search).get('world')||decodeURIComponent(savedWorld);window.__biniansSelectedWorld=selectedWorld;
const baseFetch=window.fetch.bind(window);
window.fetch=(url,options)=>baseFetch((url==='/api/state'||url==='/api/graphs'||url==='/api/patterns')?`${url}${selectedWorld?`?world=${encodeURIComponent(selectedWorld)}`:''}`:url,options);
function setupPopulationFilter(data){const body=document.querySelector('#population');if(!body)return;document.querySelector('#population-filter')?.remove();let status=document.querySelector('#population-status-filter'),generation=document.querySelector('#population-generation-filter');if(!status){const heading=document.querySelector('.table-wrap h2'),controls=document.createElement('span');controls.id='population-controls';controls.style.cssText='margin-left:12px;white-space:nowrap;font:14px ui-monospace,SFMono-Regular,Menlo,monospace;font-weight:400;vertical-align:middle';status=document.createElement('select');status.id='population-status-filter';status.className='world-picker';status.setAttribute('aria-label','Life status');status.innerHTML='<option value="all">All status</option><option value="alive">Alive</option><option value="dead">Dead</option>';generation=document.createElement('select');generation.id='population-generation-filter';generation.className='world-picker';generation.setAttribute('aria-label','Generation');generation.style.marginLeft='7px';controls.append(status,generation);heading.append(controls)}const generations=[...new Set(data.binnians.map(b=>b.generation))].sort((a,b)=>a-b),signature=generations.join(',');if(generation.dataset.generations!==signature){const selected=generation.value||'all';generation.innerHTML='<option value="all">All generations</option>'+generations.map(g=>`<option value="gen-${g}">Generation ${g}</option>`).join('');generation.dataset.generations=signature;generation.value=[...generation.options].some(option=>option.value===selected)?selected:'all'}const apply=()=>Array.from(body.rows).forEach((row,index)=>{const b=data.binnians[index],statusMatch=status.value==='all'||(status.value==='alive'&&b.alive)||(status.value==='dead'&&!b.alive),generationMatch=generation.value==='all'||generation.value===`gen-${b.generation}`;row.hidden=!(statusMatch&&generationMatch)});status.onchange=apply;generation.onchange=apply;apply()}
const originalRender=render;window.render=d=>{originalRender(d);document.querySelector('#world-loader')?.classList.add('hidden');setupPopulationFilter(d);if(d.model_name)connection.textContent+=` · model ${d.model_name}`;const closed=d.world_control;let banner=document.querySelector('#closure-note');if(!closed||closed.status!=='closed'){banner?.remove();return}if(!banner){banner=document.createElement('section');banner.id='closure-note';banner.className='panel';banner.style.cssText='margin:16px 0;border-left:5px solid var(--danger);font:700 22px/1.3 Georgia,serif';document.querySelector('.top').after(banner)}banner.textContent=`WORLD CLOSED — ${closed.closure_note}`};
(async()=>{const picker=document.createElement('select');picker.className='world-picker';picker.innerHTML='<option value="">Default world</option>';try{const worlds=await baseFetch('/api/worlds').then(r=>r.json());worlds.forEach(w=>picker.insertAdjacentHTML('beforeend',`<option value="${w.name}">${w.name}${w.world_control?.status==='closed'?' - closed':''}</option>`));picker.value=selectedWorld}catch{}picker.onchange=()=>{selectedWorld=picker.value;window.__biniansSelectedWorld=selectedWorld;document.cookie=`binians_world=${encodeURIComponent(selectedWorld)}; path=/; max-age=31536000; SameSite=Lax`;const url=new URL(location);selectedWorld?url.searchParams.set('world',url.searchParams.set('world',selectedWorld)):url.searchParams.delete('world');history.replaceState(null,'',url);refresh()};const links=document.querySelector('.links');links.prepend(picker);const mode=document.createElement('div');mode.setAttribute('aria-label','Simulation mode');mode.style.cssText='display:flex;border:1px solid var(--line);border-radius:7px;overflow:hidden;margin-left:5px';mode.innerHTML='<a href="/" style="padding:7px 10px;background:var(--accent);color:#fff;font-size:12px;font-weight:700">Real</a><a href="/sandbox" style="padding:7px 10px;color:var(--muted);font-size:12px">Sandbox</a>';links.append(mode)})();
</script>"""

WORLD_PICKER_SCRIPT = WORLD_PICKER_SCRIPT.replace("</script>", ";if(selectedWorld){const fixedUrl=new URL(location);fixedUrl.searchParams.set('world',selectedWorld);history.replaceState(null,'',fixedUrl)}</script>")
WORLD_PICKER_SCRIPT = WORLD_PICKER_SCRIPT.replace("selectedWorld?url.searchParams.set('world',url.searchParams.set('world',selectedWorld)):url.searchParams.delete('world');", "selectedWorld?url.searchParams.set('world',selectedWorld):url.searchParams.delete('world');")

PIE_CHART_SCRIPT = """<script>
function deathPie(items){
  const target=document.querySelector('#causes');
  if(!items.length){target.innerHTML='<span class="connection">No deaths yet.</span>';return}
  const colors=['#b7443f','#bc791a','#247244','#5a78a8','#8c5ea5'];
  const total=items.reduce((sum,item)=>sum+item.value,0);let angle=-Math.PI/2;
  const arc=(start,end,color)=>{const x1=120+90*Math.cos(start),y1=120+90*Math.sin(start),x2=120+90*Math.cos(end),y2=120+90*Math.sin(end),large=end-start>Math.PI?1:0;return `<path d="M120 120 L${x1} ${y1} A90 90 0 ${large} 1 ${x2} ${y2} Z" fill="${color}"/>`};
  const paths=items.map((item,index)=>{const next=angle+item.value/total*Math.PI*2;const path=arc(angle,next,colors[index%colors.length]);angle=next;return path}).join('');
  target.innerHTML=`<svg viewBox="0 0 240 240" style="width:190px;max-width:48%;vertical-align:middle">${paths}<circle cx="120" cy="120" r="45" fill="var(--panel)"/><text x="120" y="116" text-anchor="middle" fill="var(--ink)" font-size="22" font-weight="700">${total}</text><text x="120" y="137" text-anchor="middle" fill="var(--muted)" font-size="11">deaths</text></svg><div style="display:inline-grid;gap:9px;vertical-align:middle;margin-left:16px">${items.map((item,index)=>`<span><i style="display:inline-block;width:10px;height:10px;background:${colors[index%colors.length]};margin-right:7px"></i>${item.label}: <b>${item.value}</b></span>`).join('')}</div>`;
}
function expectancyPie(items){
  const target=document.querySelector('#expectancy');
  if(!items.length){target.innerHTML='<span class="connection">No completed lifetimes yet.</span>';return}
  const colors=['#5a78a8','#247244','#bc791a','#8c5ea5','#b7443f'],total=items.reduce((sum,item)=>sum+item.value,0);let angle=-Math.PI/2;
  const paths=items.map((item,index)=>{const next=angle+item.value/total*Math.PI*2,x1=120+90*Math.cos(angle),y1=120+90*Math.sin(angle),x2=120+90*Math.cos(next),y2=120+90*Math.sin(next),large=next-angle>Math.PI?1:0;const path=`<path d="M120 120 L${x1} ${y1} A90 90 0 ${large} 1 ${x2} ${y2} Z" fill="${colors[index%colors.length]}"/>`;angle=next;return path}).join('');
  target.innerHTML=`<svg viewBox="0 0 240 240" style="width:190px;max-width:48%;vertical-align:middle">${paths}</svg><div style="display:inline-grid;gap:9px;vertical-align:middle;margin-left:16px">${items.map((item,index)=>`<span><i style="display:inline-block;width:10px;height:10px;background:${colors[index%colors.length]};margin-right:7px"></i>Gen ${item.label}: <b>${Number(item.value).toFixed(2)} days</b></span>`).join('')}</div>`;
}
function generationPie(items){
  const target=document.querySelector('#generations');
  if(!items.length){target.innerHTML='<span class="connection">No generations yet.</span>';return}
  const colors=['#247244','#bc791a','#5a78a8','#8c5ea5','#b7443f'];const total=items.reduce((sum,item)=>sum+item.value,0);let angle=-Math.PI/2;
  const paths=items.map((item,index)=>{const next=angle+item.value/total*Math.PI*2,x1=120+90*Math.cos(angle),y1=120+90*Math.sin(angle),x2=120+90*Math.cos(next),y2=120+90*Math.sin(next),large=next-angle>Math.PI?1:0;const path=`<path d="M120 120 L${x1} ${y1} A90 90 0 ${large} 1 ${x2} ${y2} Z" fill="${colors[index%colors.length]}"/>`;angle=next;return path}).join('');
  target.innerHTML=`<svg viewBox="0 0 240 240" style="width:190px;max-width:48%;vertical-align:middle">${paths}<circle cx="120" cy="120" r="45" fill="var(--panel)"/><text x="120" y="116" text-anchor="middle" fill="var(--ink)" font-size="22" font-weight="700">${total}</text><text x="120" y="137" text-anchor="middle" fill="var(--muted)" font-size="11">Binnians</text></svg><div style="display:inline-grid;gap:9px;vertical-align:middle;margin-left:16px">${items.map((item,index)=>`<span><i style="display:inline-block;width:10px;height:10px;background:${colors[index%colors.length]};margin-right:7px"></i>Gen ${item.label}: <b>${item.value}</b></span>`).join('')}</div>`;
}
function intelligencePie(items){
  const target=document.querySelector('#intelligence');
  if(!items.length){target.innerHTML='<span class="connection">No generation data yet.</span>';return}
  const colors=['#247244','#bc791a','#5a78a8','#8c5ea5','#b7443f'],total=items.reduce((sum,item)=>sum+item.value,0);let angle=-Math.PI/2;
  const paths=items.map((item,index)=>{const next=angle+item.value/total*Math.PI*2,x1=120+90*Math.cos(angle),y1=120+90*Math.sin(angle),x2=120+90*Math.cos(next),y2=120+90*Math.sin(next),large=next-angle>Math.PI?1:0;const path=`<path d="M120 120 L${x1} ${y1} A90 90 0 ${large} 1 ${x2} ${y2} Z" fill="${colors[index%colors.length]}"/>`;angle=next;return path}).join('');
  target.innerHTML=`<svg viewBox="0 0 240 240" style="width:190px;max-width:48%;vertical-align:middle">${paths}</svg><div style="display:inline-grid;gap:9px;vertical-align:middle;margin-left:16px">${items.map((item,index)=>`<span><i style="display:inline-block;width:10px;height:10px;background:${colors[index%colors.length]};margin-right:7px"></i>Gen ${item.label}: <b>${Number(item.value).toFixed(2)}%</b></span>`).join('')}</div>`;
}
const graphsRender=render;window.render=data=>{graphsRender(data);deathPie(data.causes);expectancyPie(data.expectancy.map(x=>({...x,value:x.value/data.world_cycle_seconds})));generationPie(data.generations);intelligencePie(data.intelligence)};
</script>"""

WORLD_DEATH_TIMER_FIELD = """<script>
const coldField = document.querySelector('input[name="cold_death_minutes"]');
coldField.parentElement.insertAdjacentHTML('beforebegin', '<label>Hunger at zero → death (minutes)<input name="starvation_grace_minutes" type="number" min="0.1" step="0.1" value="5"></label>');
</script>"""

WORLD_MODEL_FIELD = """<style>.model-field select{width:100%;padding:10px;border:1px solid var(--line);background:var(--paper);color:var(--ink);font:inherit}</style><script>
const populationField=document.querySelector('input[name="initial_population"]');
populationField.parentElement.insertAdjacentHTML('afterend', '<label class="model-field">Neural model<select name="model_id"><option value="binnion_V1.0">Binnion V1.0 — original</option><option value="binnion_V2.0">Binnion V2.0 — hunger-aware meals</option><option value="binnion_V3.0">Binnion V3.0 — V2 + penalize sheltered eating</option></select></label>');
</script>"""

WORLD_DETAILS_SCRIPT = """<script>
setTimeout(async()=>{const worlds=await fetch('/api/worlds').then(r=>r.json());document.querySelectorAll('.world').forEach(card=>{const name=card.querySelector('b').textContent,world=worlds.find(item=>item.name===name);if(!world)return;const details=document.createElement('details');details.style.marginTop='10px';const summary=document.createElement('summary');summary.textContent='World details';summary.style.cursor='pointer';summary.style.fontWeight='700';details.append(summary);const grid=document.createElement('div');grid.style.cssText='display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:6px 14px;margin-top:10px;font-size:12px';const values=[['Model',world.model_id||'binnion_V1.0'],['Lifespan',`${world.lifespan_days} world days`],['Hunger full → zero',`${world.hunger_minutes} min`],['Hunger zero → death',`${world.starvation_grace_minutes} min`],['Cold death',`${world.cold_death_minutes} min`],['Mate appeal',`${world.mate_appeal_hours} hr`],['Learning rate',world.learning_rate],['Exploration (active)',world.active_exploration_rate],['Population',world.initial_population],['Replenish',`${world.replenish_count} at ${world.replenish_at}`]];values.forEach(([label,value])=>{const item=document.createElement('div');item.textContent=`${label}: ${value}`;grid.append(item)});details.append(grid);card.append(details)})},100);
</script>"""

WORLD_EXPLORATION_SCRIPT = """<script>
setTimeout(async()=>{const worlds=await fetch('/api/worlds').then(r=>r.json());document.querySelectorAll('.world').forEach(card=>{const name=card.querySelector('b').textContent,world=worlds.find(item=>item.name===name);if(!world||world.world_control?.status==='closed')return;const details=document.createElement('details');details.style.marginTop='10px';const summary=document.createElement('summary');summary.textContent='Adjust random decisions';summary.style.cssText='cursor:pointer;font-weight:700';details.append(summary);const row=document.createElement('div');row.style.cssText='display:flex;gap:8px;align-items:center;margin-top:10px';const input=document.createElement('input');input.type='number';input.min='0';input.max='1';input.step='0.01';input.value=world.active_exploration_rate;input.style.cssText='width:90px;padding:6px;border:1px solid var(--line);background:var(--paper);color:var(--ink);font:inherit';const button=document.createElement('button');button.textContent='Apply';button.style.cssText='padding:6px 9px;font-size:12px';const note=document.createElement('small');note.textContent='0 = learned weights only; 0.10 = 10% random actions.';note.style.display='block';note.style.marginTop='7px';button.onclick=async()=>{const rate=Number(input.value);const response=await fetch(`/api/worlds/${encodeURIComponent(name)}/exploration`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({rate})});if(!response.ok){alert((await response.json()).detail);return}note.textContent=`Active exploration rate: ${rate}`};row.append(input,button);details.append(row,note);card.append(details)})},100);
</script>"""

WORLD_CLOSE_SCRIPT = """<script>
setTimeout(async()=>{const worlds=await fetch('/api/worlds').then(r=>r.json());document.querySelectorAll('.world').forEach(card=>{const name=card.querySelector('b').textContent;const world=worlds.find(item=>item.name===name),closed=world?.world_control?.status==='closed';if(closed){const note=document.createElement('strong');note.textContent=`CLOSED — ${world.world_control.closure_note}`;note.style.cssText='display:block;margin-top:9px;color:var(--danger)';card.append(note);return}const button=document.createElement('button');button.textContent='Close world';button.style.cssText='display:block;margin-top:8px;padding:6px 9px;font-size:12px';button.onclick=async()=>{const note=prompt(`Closure note for ${name}:`);if(!note)return;if(!confirm(`Close ${name} permanently? Its simulator will stop safely and cannot be restarted.`))return;const response=await fetch(`/api/worlds/${encodeURIComponent(name)}/close`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({note})});if(!response.ok)alert((await response.json()).detail);else location.reload()};card.append(button)})},100);
</script>"""


SANDBOX_GRAPHS_HTML = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Sandbox graphs</title><style>""" + PAGE_STYLE + """.charts{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.chart{min-height:270px}.line{width:100%;height:185px;margin-top:18px;overflow:visible}.line path{fill:none;stroke:var(--accent);stroke-width:3}.line .axis{stroke:var(--line);stroke-width:1}.bars{display:grid;gap:12px;margin-top:18px}.bar-row{display:grid;grid-template-columns:85px 1fr 48px;gap:8px;align-items:center}.bar-row i{display:block;height:18px;background:var(--accent)}.pair{display:grid;grid-template-columns:75px 1fr 1fr;gap:7px;align-items:center}.pair i{display:block;height:14px;background:var(--accent)}.pair i:last-of-type{background:var(--danger)}@media(max-width:860px){.charts{grid-template-columns:1fr}}</style></head><body><main class="shell"><nav class="nav"><a class="brand" href="/sandbox">Binnians <span>Sandbox</span></a><div class="links"><a href="/sandbox">Shared brain</a><a class="active" href="/sandbox/graphs">Graphs</a><a href="/sandbox/worlds">Sandbox worlds</a><div style="display:flex;border:1px solid var(--line);border-radius:7px;overflow:hidden;margin-left:5px"><a href="/" style="padding:7px 10px;color:var(--muted);font-size:12px">Real</a><a href="/sandbox" style="padding:7px 10px;background:var(--accent);color:#fff;font-size:12px;font-weight:700">Sandbox</a></div></div></nav><header class="top"><div><div class="eyebrow">Continuous learning analysis</div><h1>Sandbox graphs</h1></div><div id="connection" class="connection">Loading…</div></header><label style="max-width:320px">Sandbox world<select id="sandbox-picker" class="world-picker"></select></label><div class="charts" style="margin-top:16px"><section class="panel chart"><h2>Population over world days</h2><svg class="line" id="population" viewBox="0 0 600 185" preserveAspectRatio="none"></svg></section><section class="panel chart"><h2>Births and deaths</h2><p class="hint">Counts per two world-hours.</p><div id="birth-death" class="bars"></div></section><section class="panel chart"><h2>Deaths by cause</h2><div id="causes" class="bars"></div></section><section class="panel chart"><h2>Current decisions</h2><p class="hint" id="health"></p><div id="actions" class="bars"></div></section></div></main><script>
let sandboxWorld=localStorage.getItem('binians_sandbox_world')||'';async function pick(){const p=document.querySelector('#sandbox-picker'),worlds=await fetch('/api/sandbox/worlds').then(r=>r.json());p.innerHTML=worlds.map(w=>`<option value="${w.name}">${w.name}</option>`).join('');if(!worlds.some(w=>w.name===sandboxWorld))sandboxWorld=worlds[0]?.name||'';p.value=sandboxWorld;p.onchange=()=>{sandboxWorld=p.value;localStorage.setItem('binians_sandbox_world',sandboxWorld);refresh()}}function bars(id,items){const max=Math.max(1,...items.map(x=>x.value));document.querySelector(id).innerHTML=items.length?items.map(x=>`<div class="bar-row"><span>${x.label}</span><i style="width:${x.value/max*100}%"></i><b>${x.value}</b></div>`).join(''):'<span class="connection">No data yet.</span>'}function line(points){if(!points.length){population.innerHTML='';return}const maxX=Math.max(1,...points.map(p=>p.x)),maxY=Math.max(1,...points.map(p=>p.y)),path=points.map((p,i)=>`${i?'L':'M'} ${p.x/maxX*580+10} ${170-p.y/maxY*150}`).join(' ');population.innerHTML=`<path class="axis" d="M10 170 L590 170"/><path d="${path}"/>`}function pairs(items){const max=Math.max(1,...items.flatMap(x=>[x.births,x.deaths]));birth-death.innerHTML=items.length?items.slice(-12).map(x=>`<div class="pair"><span>${x.label}d</span><i style="width:${x.births/max*100}%" title="births ${x.births}"></i><i style="width:${x.deaths/max*100}%" title="deaths ${x.deaths}"></i></div>`).join(''):'<span class="connection">No births or deaths yet.</span>'}async function refresh(){try{if(!sandboxWorld)return;const r=await fetch(`/api/sandbox/graphs?world=${encodeURIComponent(sandboxWorld)}`);if(!r.ok)throw new Error((await r.json()).detail);const d=await r.json();connection.textContent=`${d.world_name} · ${d.model_name} · refreshed ${new Date().toLocaleTimeString()}`;line(d.population);pairs(d.birth_death);bars('#causes',d.causes);bars('#actions',d.actions);health.textContent=`Alive: ${d.alive} · average health: ${d.average_health.toFixed(2)}`}catch(e){connection.textContent=e.message}}pick().then(refresh);setInterval(refresh,2000);
</script></body></html>"""

SANDBOX_TOGGLE = '<div style="display:flex;border:1px solid var(--line);border-radius:7px;overflow:hidden;margin-right:5px"><a href="/" style="padding:7px 10px;color:var(--muted);font-size:12px">Real</a><a href="/sandbox" style="padding:7px 10px;background:var(--accent);color:#fff;font-size:12px;font-weight:700">Sandbox</a></div>'
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('<a href="/">Real simulation</a><a class="active" href="/sandbox">Shared brain</a>', SANDBOX_TOGGLE + '<a class="active" href="/sandbox">Shared brain</a>')
SANDBOX_WORLDS_HTML = SANDBOX_WORLDS_HTML.replace('<a href="/">Real simulation</a><a href="/sandbox">Shared brain</a>', SANDBOX_TOGGLE + '<a href="/sandbox">Shared brain</a>')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('p.innerHTML=worlds.map(w=>`<option value="${esc(w.name)}">${esc(w.name)}</option>`).join(\'\');if(!sandboxWorld&&worlds.length)sandboxWorld=worlds[0].name;', 'p.innerHTML=worlds.length?worlds.map(w=>`<option value="${esc(w.name)}">${esc(w.name)}</option>`).join(\'\'):\'<option value="">No Sandbox worlds yet</option>\';if(!worlds.length){p.disabled=true;connection.innerHTML=\'No Sandbox world exists yet. <a href="/sandbox/worlds">Create one now</a>.\';return}if(!sandboxWorld)sandboxWorld=worlds[0].name;')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('if(!sandboxWorld)sandboxWorld=worlds[0].name;', 'if(!worlds.some(w=>w.name===sandboxWorld))sandboxWorld=worlds[0].name;')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace(SANDBOX_TOGGLE, '').replace('<a href="/sandbox/worlds">Sandbox worlds</a></div></nav>', '<a href="/sandbox/worlds">Sandbox worlds</a>' + SANDBOX_TOGGLE + '</div></nav>')
SANDBOX_WORLDS_HTML = SANDBOX_WORLDS_HTML.replace(SANDBOX_TOGGLE, '').replace('<a class="active" href="/sandbox/worlds">Sandbox worlds</a></div></nav>', '<a class="active" href="/sandbox/worlds">Sandbox worlds</a>' + SANDBOX_TOGGLE + '</div></nav>')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('add-button.onclick', "document.querySelector('#add-button').onclick").replace('exploration-button.onclick', "document.querySelector('#exploration-button').onclick").replace('save-brain-button.onclick', "document.querySelector('#save-brain-button').onclick").replace('add-count.value', "document.querySelector('#add-count').value").replace('control-message.textContent', "document.querySelector('#control-message').textContent")
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('<h1>Sandbox simulation</h1>', '<div id="sky" class="eyebrow" style="font-size:15px">☀ DAY</div><h1>Sandbox simulation</h1>').replace("document.body.classList.toggle('night',!w.is_day);connection.textContent", "sky.textContent=w.is_day?'☀ DAY':'☾ NIGHT';connection.textContent")
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('<h2>Population</h2>', '<h2>Population <select id="sandbox-status-filter" class="world-picker" style="margin-left:10px"><option value="all">All</option><option value="alive">Alive</option><option value="dead">Dead</option></select></h2>').replace('<tr><td>${esc(b.name)}</td>', '<tr data-life="${b.alive?\'alive\':\'dead\'}"><td>${esc(b.name)}</td>').replace('</body>', '<script>function filterSandboxPopulation(){const value=document.querySelector("#sandbox-status-filter")?.value||"all";document.querySelectorAll("#population tr").forEach(row=>row.hidden=value!=="all"&&row.dataset.life!==value)}document.querySelector("#sandbox-status-filter")?.addEventListener("change",filterSandboxPopulation);setInterval(filterSandboxPopulation,250);</script></body>')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('<th>State</th><th>Hunger</th>', '<th>State</th><th>Death cause</th><th>Hunger</th>').replace('</td><td>${meter(b.hunger)}</td>', "</td><td>${b.alive?'—':esc(b.death_cause||'unknown')}</td><td>${meter(b.hunger)}</td>")
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('</head>', '''<style>
.sandbox-overview{display:grid;gap:22px}.sandbox-overview .hint{max-width:980px;margin:0}.sandbox-world-select{display:grid;gap:7px;max-width:330px;font-size:12px;color:var(--muted)}.sandbox-world-select .world-picker{max-width:none;width:100%}.sandbox-section-title{font:700 20px/1.1 Georgia,serif;margin:2px 0 -8px}.sandbox-overview .stats{padding:4px 0}.controls{grid-template-columns:repeat(3,minmax(220px,1fr));gap:14px;margin-top:0}.control-card{border:1px solid var(--line);background:color-mix(in srgb,var(--accent-soft) 38%,var(--panel));padding:16px;min-height:175px}.control-card b{display:block;font:700 18px/1.1 Georgia,serif}.control-card small{display:block;line-height:1.45;margin:8px 0 12px}.control-card input{height:42px}.control-card button{height:42px}.control-message{min-height:20px;margin:0;color:var(--accent);font-weight:700}@media(max-width:900px){.controls{grid-template-columns:1fr}.control-card{min-height:0}}</style></head>''').replace('<section class="panel"><h2>One shared brain</h2>', '<section class="panel sandbox-overview"><div><h2>One shared brain</h2>').replace('old age does not add a penalty.</p><label style="max-width:320px">Sandbox world<select id="sandbox-picker" class="world-picker"></select></label><div class="stats"', 'old age does not add a penalty.</p></div><label class="sandbox-world-select">Sandbox world<select id="sandbox-picker" class="world-picker"></select></label><div class="stats"').replace('</div><div class="controls"><div><b>Add Binnians</b>', '</div><h2 class="sandbox-section-title">Live controls</h2><div class="controls"><section class="control-card"><b>Add Binnians</b>').replace('<button id="add-button">Add</button></div><div><b>Exploration rate</b>', '<button id="add-button">Add</button></section><section class="control-card"><b>Exploration rate</b>').replace('<button id="exploration-button">Apply</button></div><div><b>Save shared brain</b>', '<button id="exploration-button">Apply</button></section><section class="control-card"><b>Save shared brain</b>').replace('<button id="save-brain-button" style="margin:8px 0 0">Save brain</button></div></div><div id="control-message" class="connection" style="margin-top:12px"></div>', '<button id="save-brain-button" style="margin:8px 0 0">Save brain</button></section></div><div id="control-message" class="control-message"></div>')

SANDBOX_GRAPHS_HTML = SANDBOX_GRAPHS_HTML.replace('</section><section class="panel chart"><h2>Deaths by cause</h2>', '</section><section class="panel chart"><h2>Deaths over time</h2><p class="hint">Deaths per two world-hours.</p><svg class="line" id="death-rate" viewBox="0 0 600 185" preserveAspectRatio="none"></svg></section><section class="panel chart"><h2>Deaths by cause</h2>').replace("function line(points){if(!points.length){population.innerHTML='';return}", "function line(id,points){const target=document.querySelector(id);if(!points.length){target.innerHTML='';return}").replace('population.innerHTML=`<path class="axis" d="M10 170 L590 170"/><path d="${path}"/>`}', 'target.innerHTML=`<path class="axis" d="M10 170 L590 170"/><path d="${path}"/>`}').replace('line(d.population);pairs(d.birth_death);', "line('#population',d.population);line('#death-rate',d.death_rate);pairs(d.birth_death);")
SANDBOX_GRAPHS_HTML = SANDBOX_GRAPHS_HTML.replace('birth-death.innerHTML', "document.querySelector('#birth-death').innerHTML")
SANDBOX_GRAPHS_HTML = SANDBOX_GRAPHS_HTML.replace('<section class="panel chart"><h2>Current decisions</h2>', '<section class="panel chart"><h2>Sheltered vs outside</h2><p class="hint">Current living population.</p><div id="shelter-pie"></div></section><section class="panel chart"><h2>Current decisions</h2>').replace('async function refresh(){try{if(!sandboxWorld)return;', '''function shelterPie(items){const target=document.querySelector('#shelter-pie'),total=items.reduce((sum,item)=>sum+item.value,0);if(!total){target.innerHTML='<span class="connection">No living Binnians yet.</span>';return}const colors=['#247244','#d88b27'];let angle=-Math.PI/2;const paths=items.map((item,index)=>{const next=angle+item.value/total*Math.PI*2,x1=120+90*Math.cos(angle),y1=120+90*Math.sin(angle),x2=120+90*Math.cos(next),y2=120+90*Math.sin(next),large=next-angle>Math.PI?1:0,path=`<path d="M120 120 L${x1} ${y1} A90 90 0 ${large} 1 ${x2} ${y2} Z" fill="${colors[index]}"/>`;angle=next;return path}).join('');target.innerHTML=`<div style="display:flex;align-items:center;justify-content:center;gap:22px;height:190px"><svg viewBox="0 0 240 240" style="width:165px">${paths}<circle cx="120" cy="120" r="43" fill="var(--panel)"/><text x="120" y="127" text-anchor="middle" fill="var(--ink)" font-size="24" font-weight="700">${total}</text></svg><div style="display:grid;gap:10px">${items.map((item,index)=>`<span><i style="display:inline-block;width:11px;height:11px;background:${colors[index]};margin-right:7px"></i>${item.label}: <b>${item.value}</b></span>`).join('')}</div></div>`}async function refresh(){try{if(!sandboxWorld)return;''').replace("bars('#actions',d.actions);health.textContent", "shelterPie(d.shelter);bars('#actions',d.actions);health.textContent")
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('id="sandbox-status-filter" class="world-picker" style="margin-left:10px"', 'id="sandbox-status-filter" class="world-picker" style="margin-left:10px;font:14px ui-monospace,SFMono-Regular,Menlo,monospace;font-weight:400;vertical-align:middle"')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace(").join('');events.innerHTML", ").join('');filterSandboxPopulation();events.innerHTML").replace('document.querySelector("#sandbox-status-filter")?.addEventListener("change",filterSandboxPopulation);setInterval(filterSandboxPopulation,250);', 'document.querySelector("#sandbox-status-filter")?.addEventListener("change",filterSandboxPopulation);')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('`/api/sandbox/state?world=${encodeURIComponent(sandboxWorld)}`', '`/api/sandbox/state?world=${encodeURIComponent(sandboxWorld)}&status=${encodeURIComponent(document.querySelector("#sandbox-status-filter")?.value||"all")}`').replace('<option value="dead">Dead</option></select></h2>', '<option value="dead">Dead</option></select><small id="sandbox-population-summary" class="connection" style="margin-left:9px"></small></h2>').replace("filterSandboxPopulation();events.innerHTML", "filterSandboxPopulation();document.querySelector('#sandbox-population-summary').textContent=`Showing ${d.binnians.length} of ${d.population_rows_total}`;events.innerHTML").replace('document.querySelector("#sandbox-status-filter")?.addEventListener("change",filterSandboxPopulation);', 'document.querySelector("#sandbox-status-filter")?.addEventListener("change",refresh);')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('<a class="active" href="/sandbox">Shared brain</a><a href="/sandbox/worlds">Sandbox worlds</a>', '<a class="active" href="/sandbox">Shared brain</a><a href="/sandbox/graphs">Graphs</a><a href="/sandbox/worlds">Sandbox worlds</a>')
SANDBOX_WORLDS_HTML = SANDBOX_WORLDS_HTML.replace('<a href="/sandbox">Shared brain</a><a class="active" href="/sandbox/worlds">Sandbox worlds</a>', '<a href="/sandbox">Shared brain</a><a href="/sandbox/graphs">Graphs</a><a class="active" href="/sandbox/worlds">Sandbox worlds</a>')

SANDBOX_INLINE_GRAPHS = r'''<section class="sandbox-analytics"><div><div class="eyebrow">Live analysis</div><h2>Sandbox analytics</h2><p class="hint">All values use simulated world time.</p></div><div class="sandbox-chart-grid"><section class="panel sandbox-chart"><h2>Population over world days</h2><svg id="inline-population" viewBox="0 0 600 180" preserveAspectRatio="none"></svg></section><section class="panel sandbox-chart"><h2>Deaths over time</h2><p class="hint">Deaths per two world-hours.</p><svg id="inline-deaths" viewBox="0 0 600 180" preserveAspectRatio="none"></svg></section><section class="panel sandbox-chart"><h2>Births and deaths</h2><div id="inline-birth-death" class="sandbox-bars"></div></section><section class="panel sandbox-chart"><h2>Deaths by cause</h2><div id="inline-causes" class="sandbox-bars"></div></section><section class="panel sandbox-chart"><h2>Sheltered vs outside</h2><div id="inline-shelter"></div></section><section class="panel sandbox-chart"><h2>Current decisions</h2><p id="inline-health" class="hint"></p><div id="inline-actions" class="sandbox-bars"></div></section></div></section><script>
function inlineBars(id,items){const target=document.querySelector(id),max=Math.max(1,...items.map(x=>x.value));target.innerHTML=items.length?items.map(x=>`<div class="inline-bar"><span>${x.label}</span><i style="width:${x.value/max*100}%"></i><b>${x.value}</b></div>`).join(''):'<span class="connection">No data yet.</span>'}function inlineLine(id,points){const target=document.querySelector(id);if(!points.length){target.innerHTML='';return}const maxX=Math.max(1,...points.map(p=>p.x)),maxY=Math.max(1,...points.map(p=>p.y)),path=points.map((p,i)=>`${i?'L':'M'} ${p.x/maxX*580+10} ${170-p.y/maxY*150}`).join(' ');target.innerHTML=`<path d="M10 170 L590 170" class="axis"/><path d="${path}"/>`}function inlineBirthDeath(items){const target=document.querySelector('#inline-birth-death'),max=Math.max(1,...items.flatMap(x=>[x.births,x.deaths]));target.innerHTML=items.length?items.slice(-12).map(x=>`<div class="inline-pair"><span>${x.label}d</span><i style="width:${x.births/max*100}%" title="births ${x.births}"></i><i style="width:${x.deaths/max*100}%" title="deaths ${x.deaths}"></i></div>`).join(''):'<span class="connection">No data yet.</span>'}function inlineShelter(items){const target=document.querySelector('#inline-shelter'),total=items.reduce((sum,x)=>sum+x.value,0),colors=['#247244','#d88b27'];if(!total){target.innerHTML='<span class="connection">No living Binnians yet.</span>';return}const visible=items.filter(x=>x.value>0),solid=visible.length===1;let angle=-Math.PI/2;const arcs=items.map((item,index)=>{const next=angle+item.value/total*Math.PI*2,x1=120+90*Math.cos(angle),y1=120+90*Math.sin(angle),x2=120+90*Math.cos(next),y2=120+90*Math.sin(next),large=next-angle>Math.PI?1:0;angle=next;return `<path d="M120 120 L${x1} ${y1} A90 90 0 ${large} 1 ${x2} ${y2} Z" fill="${colors[index]}"/>`}).join('');const color=colors[items.findIndex(x=>x.value>0)];target.innerHTML=`<div class="inline-pie"><svg viewBox="0 0 240 240">${solid?`<circle cx="120" cy="120" r="90" fill="${color}"/>`:arcs}${solid?'':'<circle cx="120" cy="120" r="43" fill="var(--panel)"/>'}</svg><div>${items.map((x,i)=>`<span><i style="background:${colors[i]}"></i>${x.label}: <b>${x.value}</b></span>`).join('')}</div></div>`}async function refreshInlineGraphs(){const world=localStorage.getItem('binians_sandbox_world')||'';if(!world)return;try{const r=await fetch(`/api/sandbox/graphs?world=${encodeURIComponent(world)}`);if(!r.ok)return;const d=await r.json();inlineLine('#inline-population',d.population);inlineLine('#inline-deaths',d.death_rate);inlineBirthDeath(d.birth_death);inlineBars('#inline-causes',d.causes);inlineShelter(d.shelter);inlineBars('#inline-actions',d.actions);document.querySelector('#inline-health').textContent=`Alive: ${d.alive} · average health: ${d.average_health.toFixed(2)}`}catch{}}setInterval(refreshInlineGraphs,2000);refreshInlineGraphs();
</script>'''

LEGACY_PIE_SCRIPT = LEGACY_PIE_SCRIPT.replace('${arcs}<circle cx="120" cy="120" r="44" fill="var(--panel)"/>', '${items.filter(item=>item.value>0).length===1?`<circle cx="120" cy="120" r="90" fill="${colors[items.findIndex(item=>item.value>0)%colors.length]}"/>`:arcs}${items.filter(item=>item.value>0).length===1?\'\':\'<circle cx="120" cy="120" r="44" fill="var(--panel)"/>\'}')
LEGACY_PIE_SCRIPT = LEGACY_PIE_SCRIPT.replace('align-items:center;justify-content:center;gap:20px;height:260px', 'align-items:center;justify-content:center;gap:18px;height:260px;overflow:hidden').replace('<div style="display:grid;gap:10px">${items.map', '<div style="display:grid;gap:8px;max-height:210px;overflow:auto;padding-right:8px;font-size:13px">${items.map')
LEGACY_PIE_SCRIPT = LEGACY_PIE_SCRIPT.replace('<div style="display:grid;gap:8px;max-height:210px;overflow:auto;padding-right:8px;font-size:13px">', '<div data-chart-scroll style="display:grid;gap:8px;max-height:210px;overflow:auto;padding-right:8px;font-size:13px">')
GRAPH_SCROLL_SCRIPT = """<script>
setTimeout(()=>{const rendered=window.render;window.render=data=>{const pageY=window.scrollY,legendPositions=[...document.querySelectorAll('[data-chart-scroll]')].map(node=>node.scrollTop);rendered(data);requestAnimationFrame(()=>{window.scrollTo(0,pageY);document.querySelectorAll('[data-chart-scroll]').forEach((node,index)=>node.scrollTop=legendPositions[index]||0)})}},0);
</script>"""
GRAPH_TIMELINE_SCRIPT = """<script>
setTimeout(()=>{const top=document.querySelector('.top');if(!top)return;const saved=localStorage.getItem('binians_graph_timeline')||'day',picker=document.createElement('select');picker.className='world-picker';picker.setAttribute('aria-label','Graph timeline');picker.innerHTML='<option value="day">Day-wise</option><option value="month">Month-wise</option>';picker.value=saved;picker.onchange=()=>{localStorage.setItem('binians_graph_timeline',picker.value);refresh()};top.append(picker);const base=window.fetch.bind(window);window.fetch=(url,options)=>{if(typeof url==='string'&&url.startsWith('/api/graphs')){const target=new URL(url,location.origin);target.searchParams.set('timeline',picker.value);if(window.__biniansSelectedWorld)target.searchParams.set('world',window.__biniansSelectedWorld);return base(target.pathname+target.search,options)}return base(url,options)};refresh()},0);
</script>"""
GRAPH_PDF_SCRIPT = """<script>
setTimeout(()=>{
  const loadScript=(src,ready)=>new Promise((resolve,reject)=>{
    if(ready()) return resolve();
    const script=document.createElement('script');script.src=src;script.onload=resolve;script.onerror=()=>reject(new Error('Could not load the PDF export library.'));document.head.append(script);
  });
  const button=document.createElement('button');
  button.type='button';button.className='world-picker';button.textContent='Download PDF';
  button.style.cssText='width:auto;cursor:pointer;background:var(--accent);color:#fff;border-color:var(--accent);font-weight:700';
  button.addEventListener('click',async()=>{
    const original=button.textContent;button.disabled=true;button.textContent='Preparing PDF…';
    try{
      await loadScript('https://cdn.jsdelivr.net/npm/html2canvas@1.4.1/dist/html2canvas.min.js',()=>typeof window.html2canvas==='function');
      await loadScript('https://cdn.jsdelivr.net/npm/jspdf@2.5.1/dist/jspdf.umd.min.js',()=>Boolean(window.jspdf?.jsPDF));
      const grid=document.querySelector('.chart-grid');
      const image=await window.html2canvas(grid,{scale:2,backgroundColor:'#f6f8f4',useCORS:true});
      const pdf=new window.jspdf.jsPDF({orientation:'p',unit:'mm',format:'a4'}),margin=10,top=30,width=190,height=image.height*width/image.width,pageHeight=297,bottom=10,available=pageHeight-top-bottom;
      const world=window.__biniansSelectedWorld||'default',timeline=localStorage.getItem('binians_graph_timeline')||'day';
      let offset=0,page=0;
      while(offset<height){
        if(page++) pdf.addPage();
        pdf.setFontSize(16);pdf.text('Binnians graph report',margin,13);
        const graphData=window.__biniansGraphData||{},model=graphData.model_name||'Unknown model',details=graphData.world_details||{},elapsed=((graphData.world_seconds||0)/(graphData.world_cycle_seconds||1)).toFixed(2);
        pdf.setFontSize(8);pdf.text(`World: ${world}  ·  Model: ${model}  ·  Elapsed: ${elapsed} world days  ·  Timeline: ${timeline}  ·  Exported: ${new Date().toLocaleString()}`,margin,19);
        pdf.text(`Day/night: ${details.day_minutes??'—'}m / ${details.night_minutes??'—'}m  ·  Lifespan: ${details.lifespan_days??'—'} days  ·  Hunger: ${details.hunger_minutes??'—'}m + ${details.starvation_grace_minutes??'—'}m grace  ·  Cold death: ${details.cold_death_minutes??'—'}m`,margin,23);
        pdf.text(`Learning rate: ${details.learning_rate??'—'}  ·  Exploration rate: ${details.exploration_rate??'—'}`,margin,27);
        pdf.addImage(image.toDataURL('image/png'),'PNG',margin,top-offset,width,height);
        offset+=available;
      }
      pdf.save(`binians-${String(world).replace(/[^a-z0-9_-]/gi,'-')}-${timeline}-graphs.pdf`);
    }catch(error){alert(error.message||'The PDF could not be created.');}
    finally{button.disabled=false;button.textContent=original;}
  });
  document.querySelector('.top')?.append(button);
},0);
</script>"""
CHARTS_HTML = CHARTS_HTML.replace('<section class="panel chart-card"><h2>Deaths by cause</h2>', '<section class="panel chart-card"><h2>Deaths by cause over time</h2><p class="hint">Deaths by cause per selected period.</p><canvas id="death-trends"></canvas></section><section class="panel chart-card"><h2>Population vs deaths</h2><p class="hint">Population and total deaths per selected period.</p><canvas id="population-vs-deaths"></canvas></section><section class="panel chart-card"><h2>Deaths by cause</h2>')
CHARTS_HTML = CHARTS_HTML.replace('<section class="panel chart-card"><h2>Survival intelligence by generation</h2>', '<section class="panel chart-card"><h2>Birth-time spread by generation</h2><p class="hint">Standard deviation of birth timing in world days. Lower means a tighter birth period.</p><canvas id="birth-stddev"></canvas></section><section class="panel chart-card"><h2>Survival intelligence by generation</h2>')
CHARTS_HTML = CHARTS_HTML.replace('function render(d){', 'function render(d){window.__biniansGraphData=d;')
CHARTS_HTML = CHARTS_HTML.replace("grid:{color:'rgba(101,115,106,.15)'}}}})}else", "grid:{color:'rgba(101,115,106,.15)'}}}}})}else")
CHARTS_HTML = CHARTS_HTML.replace("d.population.map(p=>`${Math.floor(p.x/60)}m`)", "d.population.map(p=>`${d.timeline==='month'?'Month':'Day'} ${Math.floor(p.x/(d.timeline==='month'?d.world_cycle_seconds*30:d.world_cycle_seconds))+1}`)")
CHARTS_HTML = CHARTS_HTML.replace(
    'function render(d){window.__biniansGraphData=d;',
    '''function populationVsDeaths(d){const unit=d.timeline==='month'?'Month':'Day',bucket=d.timeline==='month'?d.world_cycle_seconds*30:d.world_cycle_seconds,labels=d.population.map(point=>`${unit} ${Math.floor(point.x/bucket)+1}`),deathMap=new Map((d.death_series||[]).map(item=>[String(item.label),(item.cold||0)+(item.starvation||0)+(item.old_age||0)])),deaths=d.population.map(point=>deathMap.get(String(Math.floor(point.x/bucket)+1))||0),data={labels,datasets:[{label:'Population',data:d.population.map(point=>point.y),borderColor:'#247244',backgroundColor:'#247244',borderWidth:2,pointRadius:2,tension:.25,yAxisID:'population'},{label:'Deaths',data:deaths,borderColor:'#c84d4b',backgroundColor:'#c84d4b',borderWidth:2,pointRadius:2,tension:.25,yAxisID:'deaths'}]};if(!charts['population-vs-deaths']){charts['population-vs-deaths']=new Chart(document.getElementById('population-vs-deaths'),{type:'line',data,options:{responsive:true,maintainAspectRatio:false,animation:false,plugins:{legend:{position:'bottom',labels:{boxWidth:12}}},scales:{x:{grid:{display:false}},population:{beginAtZero:true,position:'left',ticks:{precision:0},grid:{color:'rgba(101,115,106,.15)'}},deaths:{beginAtZero:true,position:'right',ticks:{precision:0},grid:{drawOnChartArea:false}}}}})}else{charts['population-vs-deaths'].data=data;charts['population-vs-deaths'].update('none')}}function deathTrend(items){const labels=items.map(item=>`Period ${item.label}`),datasets=[['cold','#557aaf'],['starvation','#d88b27'],['old_age','#247244']].map(([label,color])=>({label,data:items.map(item=>item[label]||0),borderColor:color,backgroundColor:color,borderWidth:2,pointRadius:2,tension:.25,fill:false}));const data={labels,datasets};if(!charts['death-trends']){charts['death-trends']=new Chart(document.getElementById('death-trends'),{type:'line',data,options:{responsive:true,maintainAspectRatio:false,animation:false,plugins:{legend:{position:'bottom',labels:{boxWidth:12}}},scales:{x:{grid:{display:false}},y:{beginAtZero:true,ticks:{precision:0},grid:{color:'rgba(101,115,106,.15)'}}}}})}else{charts['death-trends'].data=data;charts['death-trends'].update('none')}}function render(d){window.__biniansGraphData=d;'''
).replace(
    "d.population.map(p=>p.y),'Population');legacyPie('causes'",
    "d.population.map(p=>p.y),'Population');deathTrend(d.death_series||[]);legacyPie('causes'",
)
CHARTS_HTML = CHARTS_HTML.replace(
    "connection.textContent=`Refreshed ${new Date().toLocaleTimeString()}`;chart('population'",
    "connection.textContent=`Refreshed ${new Date().toLocaleTimeString()}`;deathTrend(d.death_series||[]);populationVsDeaths(d);chart('population'",
)
CHARTS_HTML = CHARTS_HTML.replace(
    "chart('current-generations','bar',d.current_generations.map(x=>`Gen ${x.label}`),d.current_generations.map(x=>x.value),'Current population');",
    "chart('current-generations','bar',d.current_generations.map(x=>`Gen ${x.label}`),d.current_generations.map(x=>x.value),'Current population');chart('birth-stddev','bar',(d.birth_stddev||[]).map(x=>`Gen ${x.label}`),(d.birth_stddev||[]).map(x=>x.value),'Birth-time standard deviation');",
)
CHARTS_HTML = CHARTS_HTML.replace(
    "Number(c.raw).toFixed(id==='expectancy'||id==='intelligence'?2:0)}${id==='expectancy'?' world days':id==='intelligence'?'%':''}",
    "Number(c.raw).toFixed(id==='expectancy'||id==='intelligence'||id==='birth-stddev'?2:0)}${id==='expectancy'||id==='birth-stddev'?' world days':id==='intelligence'?'%':''}",
)
SANDBOX_GRAPHS_HTML = SANDBOX_GRAPHS_HTML.replace('${paths}<circle cx="120" cy="120" r="43" fill="var(--panel)"/>', '${items.filter(item=>item.value>0).length===1?`<circle cx="120" cy="120" r="90" fill="${colors[items.findIndex(item=>item.value>0)]}"/>`:paths}${items.filter(item=>item.value>0).length===1?\'\':\'<circle cx="120" cy="120" r="43" fill="var(--panel)"/>\'}')

SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('</head>', '''<style>
.sandbox-sky-fixed{position:fixed;top:14px;right:18px;z-index:20;padding:7px 10px;border:1px solid var(--line);background:var(--panel);border-radius:6px}.sandbox-events-grid{grid-template-columns:1fr}.sandbox-events-grid .table-wrap{display:none}.sandbox-analytics{margin-top:26px}.sandbox-analytics>div>h2{font:700 28px/1.1 Georgia,serif;margin:0}.sandbox-chart-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-top:16px}.sandbox-chart{min-height:260px}.sandbox-chart svg{width:100%;height:180px;margin-top:14px}.sandbox-chart svg path{fill:none;stroke:var(--accent);stroke-width:3}.sandbox-chart svg .axis{stroke:var(--line);stroke-width:1}.sandbox-bars{display:grid;gap:11px;margin-top:18px}.inline-bar{display:grid;grid-template-columns:90px 1fr 46px;gap:8px;align-items:center}.inline-bar i{display:block;height:17px;background:var(--accent)}.inline-pair{display:grid;grid-template-columns:70px 1fr 1fr;gap:7px;align-items:center}.inline-pair i{height:14px;background:var(--accent)}.inline-pair i:last-of-type{background:var(--danger)}.inline-pie{display:flex;align-items:center;justify-content:center;gap:20px;height:190px}.inline-pie svg{width:165px;height:165px;margin:0}.inline-pie svg path{stroke:none}.inline-pie div{display:grid;gap:9px}.inline-pie i{display:inline-block;width:11px;height:11px;margin-right:7px}@media(max-width:860px){.sandbox-chart-grid{grid-template-columns:1fr}}</style></head>''').replace('id="sky" class="eyebrow" style="font-size:15px"', 'id="sky" class="eyebrow sandbox-sky-fixed" style="font-size:15px"').replace('<div class="grid"><section class="panel table-wrap">', '<div class="grid sandbox-events-grid"><section class="panel table-wrap">').replace('<a class="active" href="/sandbox">Shared brain</a><a href="/sandbox/graphs">Graphs</a><a href="/sandbox/worlds">Sandbox worlds</a>', '<a class="active" href="/sandbox">Shared brain</a><a href="/sandbox/worlds">Sandbox worlds</a>').replace('</main>', SANDBOX_INLINE_GRAPHS + '</main>').replace('<div id="control-message" class="control-message"></div>', '<div id="control-message" class="control-message"></div><button id="close-sandbox-world" style="background:var(--danger);border:0;color:#fff;padding:8px 11px;font:inherit;font-weight:700;cursor:pointer">Close Sandbox world</button>')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('</body>', '''<script>document.querySelector('#close-sandbox-world')?.addEventListener('click',async()=>{const note=prompt('Closure note for this Sandbox world:');if(!note)return;if(!confirm('Close this Sandbox world permanently? The simulator will stop and cannot be restarted.'))return;const world=localStorage.getItem('binians_sandbox_world')||'';const response=await fetch(`/api/sandbox/worlds/${encodeURIComponent(world)}/close`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({note})});const result=await response.json();document.querySelector('#control-message').textContent=response.ok?`WORLD CLOSED — ${result.note}`:result.detail;}</script></body>''')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace("const world=localStorage.getItem('binians_sandbox_world')||'';", "const world=document.querySelector('#sandbox-picker')?.value||localStorage.getItem('binians_sandbox_world')||'';").replace('<div class="grid sandbox-events-grid">', '<div class="grid sandbox-events-grid" style="display:none">')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('result.detail;}</script>', 'result.detail;});</script>')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('.sandbox-chart svg path{fill:none;stroke:var(--accent);stroke-width:3}.sandbox-chart svg .axis{stroke:var(--line);stroke-width:1}', '#inline-population path,#inline-deaths path{fill:none;stroke:var(--accent);stroke-width:3}#inline-population .axis,#inline-deaths .axis{stroke:var(--line);stroke-width:1}.inline-pie svg path{stroke:none}')
SANDBOX_DASHBOARD_HTML = SANDBOX_DASHBOARD_HTML.replace('</body>', '''<script>
const sandboxBaseRender=window.render;
window.render=data=>{
  sandboxBaseRender(data);
  const closed=data.world_control?.status==='closed',button=document.querySelector('#close-sandbox-world');
  let notice=document.querySelector('#sandbox-closure-note');
  if(!closed){notice?.remove();if(button){button.hidden=false;button.disabled=false}return}
  if(button){button.hidden=true;button.disabled=true}
  if(!notice){notice=document.createElement('section');notice.id='sandbox-closure-note';notice.className='panel';notice.style.cssText='margin:16px 0;border-left:5px solid var(--danger);font:700 22px/1.3 Georgia,serif';document.querySelector('.sandbox-overview')?.before(notice)}
  notice.textContent=`SANDBOX WORLD CLOSED — ${data.world_control.closure_note||'No closure note.'}`;
  document.querySelector('#control-message').textContent='This Sandbox world is closed and its simulator has been asked to stop.';
};
</script></body>''')

if __name__ == "__main__":
    main()
