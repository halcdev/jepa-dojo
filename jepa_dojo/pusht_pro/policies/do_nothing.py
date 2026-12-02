"""Never moves. Should solve nothing; if it scores, the exam has a loophole."""
import torch


class DoNothing:
    def __init__(self, n_envs):
        self.n = n_envs

    def reset(self, goal_images):
        pass

    def act(self, images):
        return torch.zeros(self.n, 2)


def make_policy(n_envs, device):
    return DoNothing(n_envs)
