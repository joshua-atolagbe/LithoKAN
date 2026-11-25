#!/usr/bin/env python
"""Delete finished runs whose saved config differs from what their suite file now specifies
(so the resumable runner re-executes them)."""
import glob, json, os, shutil, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from lithokan.config import RunConfig

FINAL = {"main", "ablation_e", "inputs", "balancing", "sensitivity", "cv5"}
for sf in glob.glob("configs/suites/*.json"):
    s = json.load(open(sf))
    if s["suite"] not in FINAL:          # never touch tuning runs
        continue
    for seed in s.get("seeds", [42]):
        for name, ov in s["runs"].items():
            cfg = RunConfig().with_overrides({**s.get("base", {}), **ov})
            cfg.name, cfg.suite, cfg.seed = name, s["suite"], seed
            d = cfg.run_dir
            if os.path.exists(os.path.join(d, "config.json")) and not os.path.islink(os.path.dirname(d)):
                # normalise both through RunConfig so fields added later compare as their defaults
                saved = RunConfig.from_dict(json.load(open(os.path.join(d, "config.json"))))
                if json.dumps(saved.to_dict(), sort_keys=True, default=list) != \
                        json.dumps(cfg.to_dict(), sort_keys=True, default=list):
                    print("stale ->", d)
                    shutil.rmtree(d)
