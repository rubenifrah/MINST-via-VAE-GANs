import torch
import torch.nn as nn
import torch.optim as optim
from typing import Optional
from utils.utils_all import kl_divergence


def D_train(
    x: torch.Tensor,
    G: nn.Module,
    D: nn.Module,
    D_optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    sigma: float = 0,
    smoothed_label: float = 1.0,
    conditional: bool = False,
    y_onehot: Optional[torch.Tensor] = None,
    z_dim: Optional[int] = None,
    noise_VAE: bool = False,
    ZVAE: Optional[nn.Module] = None,
    eps_dim: Optional[int] = None,
) -> float:
    """Train the discriminator.

    Args:
        x: Real data batch.
        G: Generator model.
        D: Discriminator model.
        D_optimizer: Optimizer for the discriminator.
        criterion: Loss function.
        device: Device to run the computations on.
        smoothed_label: Smoothed label value for real samples.
        conditional: Whether to use conditional GAN training.
        y_onehot: One-hot encoded labels for the batch.
        z_dim: Dimension of the noise vector.
        sigma: Standard deviation for instance noise.
        noise_VAE: Whether to use noise VAE for label noise.
        VAE: Label noise VAE model.
        eps_dim: Dimension of the noise vector for VAE.
    """
    D_optimizer.zero_grad()

    # train discriminator on real
    x_real = x + sigma * torch.randn_like(x) if sigma > 0 else x
    x_real = x_real.to(device)
    y_real = torch.full((x.shape[0], 1), smoothed_label, device=device)

    if conditional:
        assert y_onehot is not None
        assert z_dim is not None

        D_output_real = D(torch.cat([x_real, y_onehot], dim=1))

    else:
        D_output_real = D(x_real)

    D_real_loss = criterion(D_output_real, y_real)

    # train discriminator on fake
    if conditional:
        assert y_onehot is not None
        assert z_dim is not None

        if noise_VAE:
            assert ZVAE is not None
            assert eps_dim is not None

            with torch.no_grad():
                eps_fake = torch.randn(x.shape[0], eps_dim, device=device)
                z, _, _ = ZVAE(y_onehot, eps_fake)
        else:
            z = torch.randn(x.shape[0], z_dim, device=device)

        z_conditional = torch.cat([z, y_onehot], dim=1)  # (batch_size, 100)
        x_fake = G(z_conditional).view(x.shape[0], -1)

    else:
        z = torch.randn(x.shape[0], 100, device=device)
        x_fake = G(z)

    x_fake = x_fake + sigma * torch.randn_like(x_fake) if sigma > 0 else x_fake
    y_fake = torch.zeros(x.shape[0], 1, device=device)

    if conditional:
        assert y_onehot is not None

        D_output_fake = D(torch.cat([x_fake.detach(), y_onehot], dim=1))

    else:
        D_output_fake = D(x_fake.detach())

    D_fake_loss = criterion(D_output_fake, y_fake)

    # gradient backprop & optimize ONLY D's parameters
    D_loss = D_real_loss + D_fake_loss
    D_loss.backward()
    D_optimizer.step()

    return D_loss.data.item()


def G_train(
    x: torch.Tensor,
    G: nn.Module,
    D: nn.Module,
    G_optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    smoothed_label: float = 1.0,
    conditional: bool = False,
    y_onehot: Optional[torch.Tensor] = None,
    z_dim: Optional[int] = None,
    noise_VAE: bool = False,
    ZVAE: Optional[nn.Module] = None,
    eps_dim: Optional[int] = None,
    beta_kl: Optional[float] = 0.0,
) -> float:
    """Train the generator.

    Args:
        x: Real data batch.
        G: Generator model.
        D: Discriminator model.
        G_optimizer: Optimizer for the generator.
        criterion: Loss function.
        device: Device to run the computations on.
        smoothed_label: Smoothed label value for real samples.
        conditional: Whether to use conditional GAN training.
        y_onehot: One-hot encoded labels for the batch.
        z_dim: Dimension of the noise vector.
        noise_VAE: Whether to use noise VAE for label noise.
        ZVAE: Label noise VAE model.
        eps_dim: Dimension of the noise vector for VAE.
        beta_kl: Weight of KL divergence for VAE loss.
    """
    G_optimizer.zero_grad()

    if conditional:
        assert y_onehot is not None
        assert z_dim is not None

        if noise_VAE:
            assert ZVAE is not None
            assert eps_dim is not None

            with torch.no_grad():
                eps_fake = torch.randn(x.shape[0], eps_dim, device=device)
                z, mu, logvar = ZVAE(y_onehot, eps_fake)
        else:
            z = torch.randn(x.shape[0], z_dim, device=device)

        z_conditional = torch.cat([z, y_onehot], dim=1)
        y = torch.full((x.shape[0], 1), smoothed_label, device=device)

        G_output = G(z_conditional).view(x.shape[0], -1)
        D_output = D(torch.cat([G_output, y_onehot], dim=1))

    else:
        z = torch.randn(x.shape[0], 100, device=device)
        y = torch.ones(x.shape[0], 1, device=device)

        G_output = G(z)
        D_output = D(G_output)

    if noise_VAE:
        adv_loss = criterion(D_output, y)  # fool D
        kl = kl_divergence(mu, logvar) / x.shape[0]  # average KL per batch on z
        G_loss = adv_loss + beta_kl * kl
    else:
        G_loss = criterion(D_output, y)

    # gradient backprop & optimize ONLY G's parameters
    G_loss.backward()
    G_optimizer.step()

    # if noise_VAE:
    #     return G_loss.data.item(), adv_loss.data.item(), kl.data.item()
    # else:
    #     return G_loss.data.item()

    return G_loss.data.item()
