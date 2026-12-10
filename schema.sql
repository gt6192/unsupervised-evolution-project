-- Binnians Evolution SQLite schema
-- Runtime code also creates/migrates this schema in binians/database.py.

CREATE TABLE runs (
  id INTEGER PRIMARY KEY,
  started_at REAL NOT NULL,
  stopped_at REAL,
  status TEXT NOT NULL,
  seed INTEGER
);

CREATE TABLE world_state (
  run_id INTEGER PRIMARY KEY REFERENCES runs(id),
  updated_at REAL NOT NULL,
  world_seconds REAL NOT NULL,
  is_day INTEGER NOT NULL,
  day_count INTEGER NOT NULL,
  night_count INTEGER NOT NULL,
  cycle_count INTEGER NOT NULL,
  alive_count INTEGER NOT NULL,
  total_births INTEGER NOT NULL,
  total_deaths INTEGER NOT NULL
);

CREATE TABLE binnians (
  run_id INTEGER NOT NULL REFERENCES runs(id),
  name TEXT NOT NULL,
  generation INTEGER NOT NULL,
  serial_number INTEGER NOT NULL,
  born_at REAL NOT NULL,
  died_at REAL,
  alive INTEGER NOT NULL,
  death_cause TEXT,
  hunger REAL NOT NULL,
  temperature REAL NOT NULL,
  mate_appeal REAL NOT NULL,
  sheltered INTEGER NOT NULL,
  ate_count INTEGER NOT NULL,
  cave_seconds REAL NOT NULL,
  stay_seconds REAL NOT NULL,
  last_action TEXT NOT NULL,
  health_points REAL NOT NULL DEFAULT 0,
  learning_updates INTEGER NOT NULL DEFAULT 0,
  first_parent TEXT,
  second_parent TEXT,
  PRIMARY KEY (run_id, name)
);

CREATE TABLE events (
  id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES runs(id),
  world_seconds REAL NOT NULL,
  event_type TEXT NOT NULL,
  binian_name TEXT,
  details TEXT NOT NULL
);

CREATE TABLE action_history (
  id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES runs(id),
  world_seconds REAL NOT NULL,
  binian_name TEXT NOT NULL,
  action TEXT NOT NULL
);

CREATE TABLE world_control (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  status TEXT NOT NULL DEFAULT 'open',
  closure_note TEXT,
  closed_at REAL,
  exploration_rate REAL
);

-- One retained representative neural brain per generation in Real worlds.
CREATE TABLE generation_brains (
  run_id INTEGER NOT NULL REFERENCES runs(id),
  generation INTEGER NOT NULL,
  binian_name TEXT NOT NULL,
  snapshot_type TEXT NOT NULL,
  death_cause TEXT,
  world_seconds REAL NOT NULL,
  health_points REAL NOT NULL,
  learning_updates INTEGER NOT NULL,
  hidden_weights TEXT NOT NULL,
  hidden_biases TEXT NOT NULL,
  output_weights TEXT NOT NULL,
  output_biases TEXT NOT NULL,
  PRIMARY KEY (run_id, generation)
);

-- Legacy per-Binian and per-interval brain tables may exist in earlier worlds.
CREATE TABLE brains (
  run_id INTEGER NOT NULL REFERENCES runs(id),
  binian_name TEXT NOT NULL,
  architecture TEXT NOT NULL,
  hidden_weights TEXT NOT NULL,
  hidden_biases TEXT NOT NULL,
  output_weights TEXT NOT NULL,
  output_biases TEXT NOT NULL,
  created_world_seconds REAL NOT NULL,
  PRIMARY KEY (run_id, binian_name)
);

CREATE TABLE brain_snapshots (
  id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES runs(id),
  binian_name TEXT NOT NULL,
  world_seconds REAL NOT NULL,
  snapshot_type TEXT NOT NULL,
  health_points REAL NOT NULL,
  learning_updates INTEGER NOT NULL,
  hidden_weights TEXT NOT NULL,
  hidden_biases TEXT NOT NULL,
  output_weights TEXT NOT NULL,
  output_biases TEXT NOT NULL
);

CREATE TABLE sandbox_control (
  id INTEGER PRIMARY KEY CHECK (id = 1),
  pending_additions INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE sandbox_brain_state (
  run_id INTEGER PRIMARY KEY,
  updated_world_seconds REAL NOT NULL,
  hidden_weights TEXT NOT NULL,
  hidden_biases TEXT NOT NULL,
  output_weights TEXT NOT NULL,
  output_biases TEXT NOT NULL
);

CREATE INDEX idx_events_run_time ON events(run_id, world_seconds);
CREATE INDEX idx_actions_run_bin_time ON action_history(run_id, binian_name, world_seconds);
CREATE INDEX idx_snapshots_run_bin ON brain_snapshots(run_id, binian_name, world_seconds);
