"""Test-only policy: becomes too slow after a few steps."""
import time

import torch


class Slow:
    def __init__(self, n):
        self.n, self.t = n, 0

    def reset(self, goal_images):
        pass

    def act(self, images):
        self.t += 1
        if self.t > 3:
            time.sleep(5)
        return torch.zeros(self.n, 2)


def make_policy(n_envs, device):
    return Slow(n_envs)
