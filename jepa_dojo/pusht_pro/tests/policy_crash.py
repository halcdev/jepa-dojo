"""Test-only policy: crashes on its second step."""
import torch


class Crash:
    def __init__(self, n):
        self.n, self.t = n, 0

    def reset(self, goal_images):
        pass

    def act(self, images):
        self.t += 1
        if self.t == 2:
            raise ValueError("boom")
        return torch.zeros(self.n, 2)


def make_policy(n_envs, device):
    return Crash(n_envs)
