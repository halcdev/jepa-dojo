"""Measure simulator and renderer throughput. Prints one JSON line per measurement.

python -m jepa_dojo.pusht_pro.speed --device cuda             # full run on a GPU node
python -m jepa_dojo.pusht_pro.speed --device cpu --quick      # tiny check that the script runs end to end
"""
import argparse
import json
import time

import torch

from jepa_dojo.pusht_pro.render import Renderer
from jepa_dojo.pusht_pro.sim import PushTSim, PushTState


def states(sim, B, device):
    g = torch.Generator(device="cpu").manual_seed(0)
    pos = torch.rand(B, 2, generator=g) * 300 + 100
    pose = torch.cat([torch.rand(B, 2, generator=g) * 300 + 100, torch.rand(B, 1, generator=g) * 6.28], 1)
    return sim.make_state(pos.to(device), pose.to(device))


def timed(fn, device, reps):
    fn()
    if device == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    if device == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    dev = a.device
    batches = [1, 64] if a.quick else [1, 256, 4096, 16384, 65536, 262144]
    reps = 2 if a.quick else 20
    info = {"device": dev, "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "torch": torch.__version__}
    print(json.dumps(info), flush=True)
    from jepa_dojo.pusht_pro.warp_sim import WarpPushT
    for B in batches:
        sim = WarpPushT(B, device=dev)
        st = states(PushTSim(1, device=dev), B, dev)
        act = torch.rand(B, 2, device=dev) * 2 - 1
        t0 = time.perf_counter()
        sim.step(st.pusher_pos, st.pusher_vel, st.block_pose, act)
        first_s = time.perf_counter() - t0
        sec = timed(lambda: sim.step(st.pusher_pos, st.pusher_vel, st.block_pose, act), dev, reps)
        print(json.dumps({"what": "warp sim.step", "batch": B, "first_call_s": round(first_s, 2),
                          "ms_per_step": round(sec * 1e3, 3), "env_steps_per_s": round(B / sec)}), flush=True)
    for B in ([8] if a.quick else [64, 256]):
        r = Renderer(224, device=dev, chunk=B)
        sim = PushTSim(B, device=dev)
        st = states(sim, B, dev)
        sec = timed(lambda: r.render(st.pusher_pos, st.block_pose), dev, reps)
        print(json.dumps({"what": "render 224px", "batch": B, "frames_per_s": round(B / sec)}), flush=True)
    if dev == "cuda":
        print(json.dumps({"peak_gpu_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}), flush=True)


if __name__ == "__main__":
    main()
