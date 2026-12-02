"""Random actions, smoothed so the pusher wanders instead of jittering in place. Should solve ~nothing."""
import torch


class RandomMoves:
    def __init__(self, n_envs, seed=0):
        self.n, self.g = n_envs, torch.Generator().manual_seed(seed)
        self.a = torch.zeros(n_envs, 2)

    def reset(self, goal_images):
        self.a.zero_()

    def act(self, images):
        self.a = 0.8 * self.a + 0.6 * (torch.rand(self.n, 2, generator=self.g) * 2 - 1)
        return self.a.clamp(-1, 1)


def make_policy(n_envs, device):
    return RandomMoves(n_envs)
