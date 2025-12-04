import torch
import torch.nn as nn
import torch.nn.functional as F


class Generator(nn.Module):
    def __init__(self, g_output_dim):
        super(Generator, self).__init__()
        self.fc1 = nn.Linear(100, 256)
        self.fc2 = nn.Linear(self.fc1.out_features, self.fc1.out_features * 2)
        self.fc3 = nn.Linear(self.fc2.out_features, self.fc2.out_features * 2)
        self.fc4 = nn.Linear(self.fc3.out_features, g_output_dim)

    # forward method
    def forward(self, x):
        x = F.leaky_relu(self.fc1(x), 0.2)
        x = F.leaky_relu(self.fc2(x), 0.2)
        x = F.leaky_relu(self.fc3(x), 0.2)
        return torch.tanh(self.fc4(x))


class Discriminator(nn.Module):
    def __init__(self, d_input_dim):
        super(Discriminator, self).__init__()
        self.fc1 = nn.Linear(d_input_dim, 1024)
        self.fc2 = nn.Linear(self.fc1.out_features, self.fc1.out_features // 2)
        self.fc3 = nn.Linear(self.fc2.out_features, self.fc2.out_features // 2)
        self.fc4 = nn.Linear(self.fc3.out_features, 1)

    # forward method
    def forward(self, x):
        x = F.leaky_relu(self.fc1(x), 0.2)
        x = F.leaky_relu(self.fc2(x), 0.2)
        x = F.leaky_relu(self.fc3(x), 0.2)
        return torch.sigmoid(self.fc4(x))


class LabelNoiseVAE(nn.Module):
    """
    Conditional noise VAE:
      - Input: concat([y_onehot, eps]) where y_onehot ~ one-hot (n_classes), eps ~ N(0, I) (eps_dim)
      - Outputs: mu, logvar (size z_dim), and sample z = mu + exp(0.5*logvar) * xi
      - Usage: concat([z, y_onehot]) -> size (z_dim + n_classes) = 100 for G
    """

    def __init__(self, n_classes: int = 10, z_dim: int = 90, eps_dim: int = 16, hidden: int = 128):
        super().__init__()
        self.z_dim = z_dim
        self.eps_dim = eps_dim
        in_dim = n_classes + eps_dim

        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc_mu = nn.Linear(hidden, z_dim)
        self.fc_logvar = nn.Linear(hidden, z_dim)

    def forward(self, y_onehot: torch.Tensor, eps: torch.Tensor | None = None):
        """
        y_onehot: (batch_size, n_classes)
        eps:      (batch_size, eps_dim) ~ N(0,1)  (if None, drawn automatically on the correct device)
        """
        if eps is None:
            batch_size = y_onehot.size(0)
            device = y_onehot.device
            eps = torch.randn(batch_size, self.eps_dim, device=device)

        h = torch.cat([y_onehot, eps], dim=1)
        h = F.leaky_relu(self.fc1(h), 0.2)
        h = F.leaky_relu(self.fc2(h), 0.2)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)

        std = torch.exp(0.5 * logvar)
        xi = torch.randn_like(std)
        z = mu + xi * std
        return z, mu, logvar
