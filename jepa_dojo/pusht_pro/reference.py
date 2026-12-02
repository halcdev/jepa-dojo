"""The true-physics reference: the expert planner on the grader's own task sets.

It reads the block and goal poses directly and searches in the real simulator, so it is a cheat by
design: roughly the best score possible, to read a method's score against. Needs a GPU: the 500 dev tasks took
328 s on an A100, about 250 s of it the one-time kernel compile (it rolls out 256 candidates per task).

    python -m jepa_dojo.pusht_pro.reference --split dev --out results.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import time
from dataclasses import asdict

import torch

from . import expert as E
from . import grade as G
from . import tasks as T
from . import warp_sim as W


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=sorted(G.SEEDS))
    ap.add_argument("--tasks", type=int, default=G.N_TASKS)
    ap.add_argument("--seed", type=int, default=0, help="planner seed (run twice to see its own noise)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--fused", action="store_true", help="score candidates in one launch (TrueSimPlanner's fused)")
    ap.add_argument("--out", default="", help="append the result as one JSON line to this file")
    a = ap.parse_args()
    tasks, digest = G.task_set(a.split, a.tasks)
    cfg = E.PlannerConfig()
    t0 = time.perf_counter()
    r = E.solve(tasks, cfg, a.device, T.TIME_LIMIT, seed=a.seed, log_every=50, fused=a.fused)

    class _J:                                                   # the shape summarize() reads
        solved, solved_at = r["solved"], r["solved_at"]
    s = G.summarize(tasks, _J, a.split, digest, a.tasks, T.TIME_LIMIT, None, time.perf_counter() - t0)
    row = {"policy": "true-physics planner (cheat: knows poses and physics)", "trained_on": "nothing",
           "note": json.dumps({"planner": asdict(cfg), "seed": a.seed, **({"fused": True} if a.fused else {})}),
           "jepa_dojo": G._version(), "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **s,
           "sim": f"warp-{W.kernel_from_env()}"}
    print(json.dumps(row, indent=1), flush=True)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "a") as f:
            f.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
