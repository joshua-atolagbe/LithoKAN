#!/usr/bin/env python
"""Run one configuration for one or more seeds.

Examples
--------
python scripts/run.py --name lithokan --seeds 0 1 2
python scripts/run.py --name no_memory --set model.memory=off --set train.epochs=20
python scripts/run.py --config configs/some_run.json --seeds 0
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from lithokan.config import RunConfig, parse_override
from lithokan.train import run


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="JSON RunConfig (partial is fine)")
    p.add_argument("--name", default=None)
    p.add_argument("--suite", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--set", action="append", default=[], help="dotted override, e.g. model.memory=off")
    p.add_argument("--no-save-model", action="store_true")
    a = p.parse_args()

    cfg = RunConfig.from_json(a.config) if a.config else RunConfig()
    cfg = cfg.with_overrides(dict(parse_override(s) for s in a.set))
    if a.name:
        cfg.name = a.name
    if a.suite:
        cfg.suite = a.suite
    for seed in a.seeds:
        cfg.seed = seed
        run(cfg, save_model=not a.no_save_model)


if __name__ == "__main__":
    main()
