"""Test-only policy: returns NumPy arrays (float64) instead of tensors."""
import numpy as np


def make_policy(n_envs, device):
    class Wiggle:
        def reset(self, goal_images):
            self.t = 0

        def act(self, images):
            self.t += 1
            return np.full((n_envs, 2), 0.5 if self.t % 2 else -0.5)
    return Wiggle()
