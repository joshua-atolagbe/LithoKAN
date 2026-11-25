#!/usr/bin/env python
"""Run an experiment suite (a JSON file in configs/suites/).

Suite format:
{
  "suite": "architecture",
  "seeds": [0, 1, 2],
  "base": {"train.epochs": 30},                 # overrides applied to every run
  "runs": {"A_coarse": {"model.encoder": "coarse", ...}, ...}
}
Runs whose metrics.json already exists are skipped, so a suite can be resumed.

python scripts/run_suite.py configs/suites/architecture.json [--only A_coarse F_full] [--seeds 0]
"""
import argparse
import json
import os
import sys
import time
import traceback

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lithokan.config import RunConfig
from lithokan.train import run


def main():
    p = argparse.ArgumentParser()
    p.add_argument("suite_file")
    p.add_argument("--only", nargs="+", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=None)
    p.add_argument("--set", action="append", default=[], help="extra dotted override applied to all runs")
    a = p.parse_args()

    with open(a.suite_file) as f:
        suite = json.load(f)
    seeds = a.seeds or suite.get("seeds", [0])
    from lithokan.config import parse_override
    extra = dict(parse_override(s) for s in a.set)
    os.makedirs("runs/logs", exist_ok=True)
    failures = []
    # seed-major order: every configuration gets seed 0 before any gets seed 1
    for seed in seeds:
        for name, ov in suite["runs"].items():
            if a.only and name not in a.only:
                continue
            cfg = RunConfig().with_overrides({**suite.get("base", {}), **ov, **extra})
            cfg.name, cfg.suite, cfg.seed = name, suite["suite"], seed
            if os.path.exists(os.path.join(cfg.run_dir, "metrics.json")):
                print(f"skip {cfg.run_dir} (done)")
                continue
            t0 = time.time()
            try:
                run(cfg, save_model=suite.get("save_model", True))
            except Exception:  # noqa: BLE001 - log failed runs, keep the suite going
                tb = traceback.format_exc()
                print(tb)
                failures.append({"run": cfg.run_dir, "error": tb})
                with open(f"runs/logs/failed_{suite['suite']}.json", "w") as f:
                    json.dump(failures, f, indent=2)
            print(f"done {cfg.run_dir} in {(time.time() - t0) / 60:.1f} min", flush=True)
    print(f"suite '{suite['suite']}' finished with {len(failures)} failure(s)")


if __name__ == "__main__":
    main()
