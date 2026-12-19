<p align="center"><img src="../../assets/pusht_pro_hero.png" alt="Push-T Pro" width="100%"></p>

# Push-T Pro

Push-T Pro keeps the 512 × 512 px table, the round pusher, the T-shaped block, the relative actions and the images from standard Push-T. The tasks are different, and so is the training data that ships with them.

- Each task's start and goal are drawn uniformly over the table, at any position and angle where the whole T fits. No task starts already solved.
- The training data is play. A scripted explorer pushes the block from random sides and wanders the table, aiming with the block's true pose but never seeing a goal. There are no expert demos, though any episode can be read as reaching wherever it ended up. Every result says what it was trained on.
- The goal is given only as an image of the goal scene, pusher included, with no green outline. The policy never sees a pose.

<p align="center"><img src="../../assets/pusht_pro_tasks.gif" alt="Left, the training data, goal-free play with no expert demos. Right, Push-T Pro tasks with a random start and goal, played by the true-physics reference planner." width="100%"></p>

## How it differs from standard Push-T

<p align="center"><img src="../../assets/pusht_pro_spread.png" alt="Goal positions of 500 evaluation tasks each. Standard Push-T goals bunch up in the centre and 91% have a near-copy in another training episode. Push-T Pro dev goals cover the whole table and none do. A typical task moves the T 29 px and turns it 10 degrees in standard Push-T, against 185 px and 89 degrees in Push-T Pro." width="100%"></p>

The standard world-model evaluation cuts its test tasks from the same expert demos the model trains on, and 91% of them already have a near-copy in the training data.* Push-T Pro's tasks cover the whole table, and none of its 500 dev tasks has a near-copy in the play data.

\* A near-copy is a different training episode that passes within the success tolerance of the task's start (pusher and block within 20 px and 20°) and then reaches its goal within 50 steps. 500 standard test tasks, 95% CI 89–94%.

## Rules

| | |
|---|---|
| Table | 512 × 512 px with walls. The pusher is a disc of radius 15 px and the T is 120 × 120 px. |
| Action | A relative move of the pusher's target point, in [-1, 1]² × 100 px. A PD controller follows the target. |
| Control | 10 Hz, with 10 physics substeps per action |
| Success | The block's centre of mass within 20 px and its angle within 20° of the goal, held for 10 steps in a row. Where the pusher ends up doesn't count. |
| Time limit | 300 steps per task. The true-physics planner's median is 30. |
| Task sets | `dev` and `test`, 500 tasks each, shipped as files in `data/` so every machine grades the same tasks (they were drawn from seeds 12345 and 20261201) |
| Score | The fraction solved, with a 95% Wilson interval, broken down by distance, turn and closeness to a wall |

Tune on `dev` and report `test`, ideally running `test` once per method. Both sets are public, so keeping `test` clean is up to you.

### Physics

`sim.py` is the readable PyTorch version, and `warp_sim.py` does the same arithmetic in one NVIDIA Warp kernel. `tests/test_warp.py` checks that the two agree.

Geometry and control match the original Push-T, and pushing is quasi-static like the original, so the block only moves while it's being pushed. A few things are cleaner than the original. Contacts use sequential impulses with speculative contacts, so nothing tunnels. Pusher–block and block–wall contacts have Coulomb friction (μ = 0.3). The block's centre of mass and moment of inertia are computed exactly, and the walls stop the pusher too.

## Writing a policy

```python
# mylab/policy.py
import torch

class Policy:
    def __init__(self, n_envs, device, ckpt=None):
        self.n = n_envs

    def reset(self, goal_images):        # uint8 [B, 224, 224, 3], once at the start
        self.goal = goal_images

    def act(self, images):               # uint8 [B, 224, 224, 3], every step
        return torch.zeros(self.n, 2)    # float [B, 2] in [-1, 1]

def make_policy(n_envs, device, arg=None):
    return Policy(n_envs, device, arg)
```

```bash
python -m jepa_dojo.pusht_pro.grade --policy mylab.policy --policy-arg ckpt.pt --split dev
python -m jepa_dojo.pusht_pro.grade --policy mylab.policy --policy-arg ckpt.pt --split test \
    --trained-on "play 400k" --out results.jsonl
```

All 500 tasks run as one batch. The policy runs in its own process and gets only images. If that process imports the benchmark's internals (the simulator, the task sampler or the renderer), the result lists them under `"privileged"`.

`--tasks 50` gives a quick look, but report numbers on the full set. `--sim torch` swaps in the slow PyTorch physics for debugging, but report numbers from the default Warp physics.

### Optional exercise — precision holds

How accurately can the policy place the T and hold its angle? Run the same policy on the same tasks
with a tighter stopping rule. The ordinary grade uses 20 table pixels and 20°. For this unofficial
exercise, `--precision 5` requires 5 px and 5°, and `--precision 1` requires 1 px and 1°.

```bash
python -m jepa_dojo.pusht_pro.grade --policy mylab.policy --policy-arg ckpt.pt --split dev
python -m jepa_dojo.pusht_pro.grade --policy mylab.policy --policy-arg ckpt.pt --split dev --precision 5 --out dev-5.jsonl
python -m jepa_dojo.pusht_pro.grade --policy mylab.policy --policy-arg ckpt.pt --split dev --precision 1 --out dev-1.jsonl
```

Each command starts a fresh run. The grader checks the distance between the two centres of mass on
the 512 × 512 table and the shortest angle difference. Both must be within tolerance on the same
10 consecutive steps. A miss resets the count. The policy keeps acting until the selected hold
completes or the usual limits apply. Scoring a recording that ended on an ordinary hold would miss
any later corrections. A policy that stops itself at the ordinary tolerance may need finer control.

Exercise records have `"exercise": "precision"`, `"official": false`, `position_px`, `angle_deg` and
`hold_steps`. Read `result.solved` and `result.steps_to_solve_median` (successful tasks only).
Each exercise needs a new `--out` file. Omitting `--precision` keeps the standard grade and its
usual JSON format.

Compare results with the same task digest, training data and planning budget. Report any changes
to the policy, including its own stopping rule, separately from runs with a frozen policy.

For a CPU check without a trained model, the first command below should give zero successes.

```bash
python -m jepa_dojo.pusht_pro.grade --policy jepa_dojo.pusht_pro.policies.do_nothing --device cpu --tasks 2 --precision 5
python -m pytest jepa_dojo/pusht_pro/tests/test_precision.py -q
```

## Training data

```bash
python -m jepa_dojo.pusht_pro.play --out play.pt     # 2,000 episodes × 200 steps, about 14 MB
```

The file only holds states and actions. To get frames, render them with the grader's own renderer:

```python
import torch
from jepa_dojo.pusht_pro.render import Renderer      # fine for training; keep it out of the graded policy

arrays = torch.load("play.pt")["arrays"]         # pusher_pos [E,201,2], block_pose [E,201,3], action [E,200,2], ...
frames = Renderer(224, device="cuda").render(arrays["pusher_pos"][0], arrays["block_pose"][0])   # uint8 [201,224,224,3]
```

`render_fast.FastRenderer` draws the same images much faster on a GPU, which helps when training at scale.

The first 125, 500 and 2,000 episodes are the 25k, 100k and 400k-step sizes, so a data-efficiency curve compares like with like. The play set behind the results below has digest `8d3a37dad7a5`, and the command tells you whether yours matches. On Linux x86-64 with the default arguments it comes out the same bit for bit (checked with torch 2.14 and 2.15, Warp 1.19 and 1.20). On Windows the physics differs in the last bits and the episodes drift apart over 200 steps, so the set is similar but not identical. macOS hasn't been checked yet and may differ the same way.

## Results

Dev set, 500 tasks, 300 steps.

| Method | Learned from | Solved | 95% CI |
|---|---|---|---|
| Do nothing (`policies.do_nothing`) | nothing | 0.000 | 0.000–0.008 |
| Random moves (`policies.random_moves`) | nothing | 0.004 | 0.001–0.014 |
| LeWM recipe, retrained on play* | play, 380k of the 400k steps | 0.000 | 0.000–0.008 |
| Goal-conditioned behaviour cloning* | play, 380k of the 400k steps | 0.022 | 0.012–0.039 |
| Goal-conditioned behaviour cloning* | 1,600 expert demos | 0.082–0.110 (3 runs) | |
| True-physics planner (`reference.py`) | nothing; it knows the poses and the simulator | 0.950 | 0.927–0.966 |

\* Measured with this grader on these dev tasks. The training code for these rows isn't in this repo.

The true-physics planner is a rough ceiling. It plans with the real simulator and the real poses and solves 95% of the tasks within 300 steps. That doesn't mean the other 5% are impossible.

## Files

| File | What it is |
|---|---|
| `grade.py` | The grader (`python -m jepa_dojo.pusht_pro.grade`) |
| `tasks.py` | Task sampling and the success rule |
| `sim.py`, `warp_sim.py` | Physics: the PyTorch reference and the Warp kernel |
| `render.py`, `render_fast.py` | Images: the grader's renderer and a fused GPU version |
| `play.py` | The play data generator |
| `expert.py`, `reference.py` | The true-physics planner and its run on a task set |
| `speed.py` | Simulator and renderer throughput |
| `policies/` | Do-nothing and random baselines |
