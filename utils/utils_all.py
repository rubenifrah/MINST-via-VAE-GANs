import torch
import torch.nn as nn
import os
from typing import Optional
import re


def one_hot(labels: torch.Tensor, n_classes: int) -> torch.Tensor:
    B = labels.size(0)
    y = torch.zeros(B, n_classes, device=labels.device)
    return y.scatter_(1, labels.view(-1, 1), 1)


def weights_init(m: nn.Module):
    if isinstance(m, nn.Linear):
        nn.init.normal_(m.weight, 0.0, 0.02)
        nn.init.zeros_(m.bias)


def save_models(
    G: nn.Module,
    D: nn.Module,
    folder: str,
    ZVAE: Optional[nn.Module] = None,
    epoch: Optional[int] = None,
) -> None:
    os.makedirs(folder, exist_ok=True)
    torch.save(G.state_dict(), os.path.join(folder, f"G_{epoch}.pth"))
    torch.save(D.state_dict(), os.path.join(folder, f"D_{epoch}.pth"))
    if ZVAE is not None and epoch is not None:
        path_z = os.path.join("checkpoints", f"noise_vae_epoch_{epoch}.pt")
        ckpt_dir = os.path.dirname(path_z) or "."
        os.makedirs(ckpt_dir, exist_ok=True)
        z_state = (
            ZVAE.module.state_dict()
            if isinstance(ZVAE, torch.nn.DataParallel)
            else ZVAE.state_dict()
        )
        torch.save(z_state, path_z)


def find_latest_noise_vae_ckpt(ckpt_dir: str) -> Optional[str]:
    """Cherche le dernier checkpoint noise_vae_epoch_*.pt"""
    if not os.path.isdir(ckpt_dir):
        return None
    pattern = re.compile(r"^noise_vae_epoch_(\d+)\.pt$")
    found = []
    for f in os.listdir(ckpt_dir):
        m = pattern.match(f)
        if m:
            found.append((int(m.group(1)), os.path.join(ckpt_dir, f)))
    if not found:
        return None
    found.sort(key=lambda x: x[0])
    return found[-1][1]


def load_model(G, folder, device):
    ckpt_path = os.path.join(folder, "G.pth")
    ckpt = torch.load(ckpt_path, map_location=device)
    G.load_state_dict({k.replace("module.", ""): v for k, v in ckpt.items()})
    return G


def image_to_rgb(x: torch.Tensor) -> torch.Tensor:
    # imgs: [batch_size, 1, 28, 28]
    # 1. Repeat grayscale channel to RGB
    x_rgb = x.repeat(1, 3, 1, 1)  # [batch_size, 3, 28, 28]
    return x_rgb


def kl_divergence(mu, logvar):
    # KL(q(z|y,eps) || N(0,I)) = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
