"""Data augmentation chay tren GPU cho ca batch (xoay, dich, zoom, lat ngang)."""
import math
import torch
import torch.nn.functional as F


def augment_batch(x, rotation=10.0, shift=0.1, zoom=0.1, flip=True):
    """x: B x 1 x H x W (float). Moi anh duoc bien doi ngau nhien rieng."""
    B, dev = x.size(0), x.device
    r = lambda: torch.rand(B, device=dev) * 2 - 1           # uniform [-1, 1]
    ang = r() * rotation * math.pi / 180.0
    s = 1.0 / (1.0 + r() * zoom)                            # zoom in/out
    tx, ty = r() * shift * 2, r() * shift * 2               # toa do chuan hoa [-1,1]
    f = torch.where(torch.rand(B, device=dev) < 0.5, -1.0, 1.0) if flip else torch.ones(B, device=dev)
    cos, sin = torch.cos(ang) * s, torch.sin(ang) * s
    theta = torch.stack([
        torch.stack([cos * f, -sin, tx], dim=1),
        torch.stack([sin * f, cos, ty], dim=1)], dim=1)     # B x 2 x 3
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
