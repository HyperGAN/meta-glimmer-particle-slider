"""The frozen particle program must build and match on every PyTorch this package accepts."""
import math

import pytest
import torch
from torch import nn

from glimmer_slider.particle_inference import freeze_raw_particle


def mlp(inputs, outputs, width):
    return nn.Sequential(nn.Linear(inputs, width), nn.LeakyReLU(.2), nn.Linear(width, outputs))


class Bridge(nn.Module):
    """Same operations as the pinned upstream routed bridge."""
    def __init__(self):
        super().__init__()
        self.router, self.net = mlp(8, 4, 16), mlp(12, 8, 48)

    def forward(self, x, particles):
        q = self.router(x)
        weights = (q @ particles.T / math.sqrt(particles.shape[1])).softmax(-1)
        return self.net(torch.cat((x, weights @ particles), dim=-1))


class Branch(nn.Module):
    def __init__(self):
        super().__init__()
        self.lora_down, self.lora_up = nn.Linear(32, 8, bias=False), nn.Linear(8, 32, bias=False)
        self.bridge = Bridge()


@pytest.mark.parametrize('shape', [(1, 1, 32), (1, 64, 32), (2, 3, 32)])
def test_frozen_program_matches_original_modules(shape):
    torch.manual_seed(5)
    branch, particles = Branch().eval().requires_grad_(False), torch.randn(128, 4)
    with torch.inference_mode():
        program = freeze_raw_particle(branch, particles)
        x = torch.randn(shape)
        assert torch.equal(program(x), branch.lora_up(branch.bridge(branch.lora_down(x), particles)))
