import torch
import torch.nn as nn
import torch.nn.functional as F


class NTXentLoss(nn.Module):
    """SimCLR contrastive loss (normalized temperature-scaled cross entropy).

    `z1[i]` and `z2[i]` are projections of two augmented views of the same x-ray;
    every other image in the batch is treated as a negative.
    """

    def __init__(self, temperature: float = 0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        batch_size = z1.shape[0]
        z = F.normalize(torch.cat([z1, z2]), dim=-1)
        sim = z @ z.T / self.temperature
        sim.fill_diagonal_(float("-inf"))
        targets = torch.arange(2 * batch_size, device=z.device).roll(batch_size)
        return F.cross_entropy(sim, targets)
