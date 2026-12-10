# Binians Evolution

CLI-first artificial-life experiment. Every Binian owns a separate neural network and updates its own weights and biases after every real-second action using health points as a reinforcement-learning signal. Mating and offspring creation are the next phase.

## Run

```bash
python3 -m binians --status-every 60
```

The experiment uses real elapsed time only; there is no simulation speed or tick setting. Every living Binian fires its network once per real second. A complete world day and night lasts 90 real minutes. `--status-every 60` prints one progress line every real minute. Press `Ctrl+C` to stop. The simulation stores all records in SQLite at `data/binians.db`.

## Observe from another terminal

```bash
cd /Users/gt/Developer/binians-evolution
source .venv/bin/activate
python3 -m binians.monitor --watch 2
```

The monitor connects to SQLite in read-only mode. It cannot control or stop the simulator. The database retains every Binian's initial, periodic, and final network snapshots, health points, lifetime statistics, and death cause. Each launch is stored as a separate run.

## Live web dashboard

With the simulator running, open another terminal:

```bash
cd /Users/gt/Developer/binians-evolution
source .venv/bin/activate
python3 -m binians.dashboard --port 8765
```

Open [http://127.0.0.1:8765](http://127.0.0.1:8765). The FastAPI dashboard is read-only and refreshes from SQLite every second.

## Current neural brain

`[hunger, temperature, mate_appeal, sheltered] -> 6 tanh neurons -> [eat, cave, leave cave, stay]`

The outputs are Q-values. Each Binian usually selects the largest value but sometimes explores a random action. After every action, its own weights and biases receive one small temporal-difference gradient update from the health-point change.

Mate appeal rises from `0` to `1` over two real hours when a Binian is healthy, and falls when it is unwell. Mating occurs only when two living Binnians both have `mate_appeal = 1`. One child receives a 50/50 parameter-level mix of both parents' learned brains. The child generation is one higher than the highest parent generation: generation 1 + generation 2 creates generation 3; generation 3 + generation 4 creates generation 5.
