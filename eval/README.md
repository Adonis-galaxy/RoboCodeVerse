# eval/bench

The parts of 3DCodeVerse's battery runner that RoboCodeVerse uses, plus the sim-ready evaluator front end.
Run from this directory with the harness importable (`pip install -e ../harness`):

* `compare_backends.py`: runs a description battery through the harness (`--arms harness:gemini-cli:<model>`), one run
  directory per description, journal in `<out>/results.jsonl`.
* `sim_audit.py`: exports each run's delivered asset to a MuJoCo package and audits it.
* `op_spec.py`: the evaluator's independent operation spec (how each joint is operated, what must be opened first).
* `simready_table.py`, `simready_final.py`: per-asset metrics used by `robocodeverse/evaluator/rounds_v6.py`.

`robocodeverse/generation/generate_pool.sh` and `robocodeverse/evaluator/evaluate_pool.sh` call these with the paper's
settings.
