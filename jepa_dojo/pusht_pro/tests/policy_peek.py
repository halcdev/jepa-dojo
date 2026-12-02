"""Test-only policy: imports the simulator, which the grader should flag as privileged."""
import torch

from jepa_dojo.pusht_pro import sim  # noqa: F401


def make_policy(n_envs, device):
    class Peek:
        def reset(self, goal_images):
            pass

        def act(self, images):
            return torch.zeros(n_envs, 2)
    return Peek()
