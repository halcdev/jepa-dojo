"""The method's side of the grader: runs in its own process and only sees images and commands.

Kept free of benchmark imports on purpose: starting this process loads only this file, so anything
from the benchmark's internals that shows up here was imported by the method itself. An audit hook
notes such imports (the simulator, the task generator, the expert, the grader, the renderer), and the
grader marks the result as "privileged".

This catches honest mistakes and casual peeking, not a determined cheat who copies the simulator
into their own code. Reading the method's code is the check for that.
"""
from __future__ import annotations

import importlib
import sys
import traceback

import torch

PRIVILEGED = tuple(f"jepa_dojo.pusht_pro.{m}" for m in (
    "sim", "warp_sim", "tasks", "expert", "play", "grade", "reference", "render", "render_fast", "speed"))


def _watch(seen):
    def hook(event, args):
        if event == "import" and args and args[0] in PRIVILEGED:
            seen.add(f"imported {args[0]}")
    sys.addaudithook(hook)


def _unload_internals():
    """Spawn re-imports the grader's own main module in this process, which loads the internals before the
    method does; a later import by the method would then raise no import event. Forget them first."""
    pkg = sys.modules.get("jepa_dojo.pusht_pro")
    for name in PRIVILEGED:
        sys.modules.pop(name, None)
        if pkg is not None and hasattr(pkg, name.rsplit(".", 1)[1]):
            delattr(pkg, name.rsplit(".", 1)[1])


def policy_worker(module, n_envs, device, arg, obs, goal, act_out, conn):
    seen = set()
    _unload_internals()
    _watch(seen)
    try:
        make = importlib.import_module(module).make_policy
        policy = make(n_envs, device) if arg is None else make(n_envs, device, arg)
        conn.send(("ready", sorted(seen)))
        while True:
            cmd, _ = conn.recv()
            if cmd == "reset":
                policy.reset(goal.clone())
            elif cmd == "act":
                a = torch.as_tensor(policy.act(obs.clone()), dtype=torch.float32).reshape(n_envs, 2)
                act_out.copy_(a.cpu())
            elif cmd == "stop":
                conn.send(("ok", sorted(seen)))
                return
            conn.send(("ok", sorted(seen)))
    except Exception:
        conn.send(("error", traceback.format_exc()))
