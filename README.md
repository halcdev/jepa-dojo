<p align="center"><img src="assets/hero.png" alt="JEPA Dojo: a red T riding a great wave" width="100%"></p>

# JEPA Dojo

JEPA Dojo is an evolving series of benchmarks built to encourage advanced JEPA world model development.

A JEPA world model is meant to learn how its world works from observation, and then use that to reach goals nobody showed it how to reach. Most of the planning results in the field come from Push-T. But on the standard Push-T evaluation, 91% of the test tasks already have a near-copy in the training data. So a high score there can't tell you whether a model learned the physics or remembered the demos.

Each benchmark here is built so a model can't pass it by remembering its training data, and runs fast enough that you can try an idea on one GPU in an afternoon. Each one comes with its own training data, a grader, and baseline scores that go from doing nothing up to a planner that uses the true simulator.

| Benchmark | What it tests | |
|---|---|---|
| [**Push-T Pro**](jepa_dojo/pusht_pro/README.md) | Reaching goals anywhere on the table from images, with no expert demos in the training data | ready |

## Push-T Pro

<p align="center"><a href="jepa_dojo/pusht_pro/README.md"><img src="assets/pusht_pro_hero.png" alt="Push-T Pro" width="100%"></a></p>

The table, the pusher, the T-shaped block and the actions are the same as in standard Push-T. What changes is the tasks and the training data. Starts and goals are drawn uniformly over the whole table, and the goal is only given as an image. The training data is goal-free play with no expert demos, and none of the 500 dev tasks has a near-copy in it.

The physics runs as a single NVIDIA Warp kernel. On an A40 it steps 225,280 environments in 4.5 ms, which works out to about 50 million environment steps a second. Grading a trivial policy on all 500 tasks took 35 seconds on a data-centre GPU and about 2 minutes on a small RTX 2000 Ada. The play data takes about 40 seconds to generate on a CPU.

| Method | Learned from | Dev, solved |
|---|---|---|
| Do nothing | nothing | 0.000 |
| Random moves | nothing | 0.004 |
| LeWM recipe, retrained on play | play | 0.000 |
| Goal-conditioned behaviour cloning | play | 0.022 |
| Goal-conditioned behaviour cloning | 1,600 expert demos | 0.08–0.11 |
| True-physics planner (knows the poses and the simulator) | nothing | 0.950 |

The rules, the policy interface and how to use the play data are in [`jepa_dojo/pusht_pro/README.md`](jepa_dojo/pusht_pro/README.md).

## Quick start

```bash
git clone https://github.com/halcdev/jepa-dojo && cd jepa-dojo
pip install -e .
python -m jepa_dojo.pusht_pro.play --out play.pt                  # training data
python -m jepa_dojo.pusht_pro.grade --policy jepa_dojo.pusht_pro.policies.random_moves --split dev
```

A policy is any Python module with a `make_policy(n_envs, device)` function, which can take a third argument such as a checkpoint path. The policy gets goal images and current images and returns actions.

You need Python 3.10 or later, PyTorch 2.1 or later and NVIDIA Warp, which installs with the package. Everything also runs on a CPU, just slower. The first run on a new GPU compiles the kernels, which takes about 4 minutes the first time only.

The default `warp-lang` wheel needs an NVIDIA driver from the R580 series or newer (`nvidia-smi` shows CUDA 13). If your driver is older, install Warp's CUDA 12 build instead:

```bash
pip install "warp-lang @ https://github.com/NVIDIA/warp/releases/download/v1.19.0/warp_lang-1.19.0+cu12-py3-none-manylinux_2_28_x86_64.whl"
```

## How a benchmark is laid out

Each benchmark has its own folder under `jepa_dojo/` with the same parts:

- `README.md`: what it tests, why existing benchmarks don't, the rules and the baselines
- `grade.py`: runs a policy in its own process on fixed task sets (`dev` for tuning, `test` for reporting) and prints one JSON result
- `tasks.py`: the task sampler and the success rule
- `data/`: the dev and test task sets as files, so every machine grades exactly the same tasks (sampling them again from a seed can come out slightly different on another OS)
- the simulator and renderer, in a readable PyTorch version and a fast Warp version, with tests that the two agree
- `play.py`: the training data generator
- `policies/`: trivial baselines, which also check that the grader can't be passed by doing nothing
- `reference.py`: a planner that uses the true simulator, so every score has a ceiling to compare against

## Related work

Push-T comes from Chi et al., [*Diffusion Policy*](https://arxiv.org/abs/2303.04137) (RSS 2023). The standard world-model evaluation is the one in [stable-worldmodel](https://arxiv.org/abs/2605.21800), used by [LeWM](https://arxiv.org/abs/2603.19312). [AnyGoal](https://arxiv.org/abs/2610.26844) (Nam et al., 2026) also asks whether world models generalize beyond expert rollouts. It uses goal-shifted variants of Push-T and three other environments, with models trained on expert data. Push-T Pro has no expert data in training at all. Every task is drawn uniformly, and no evaluation task has a near-copy in the training data (0 of the 500 dev tasks).

## Citation

```bibtex
@misc{alchaer2026jepadojo,
  author = {Haddy Alchaer},
  title  = {{JEPA Dojo}: benchmarks for world models that plan},
  year   = {2026},
  url    = {https://github.com/halcdev/jepa-dojo}
}
```

## License

MIT. The simulator, renderer and grader are a new implementation of the Push-T task.
