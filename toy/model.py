"""
Conditional ToyModel for diffusion teacher training.

Follows EDM2 ToyModel architecture with added class conditioning.
Standalone — no dnnlib/persistence dependencies.
"""

import numpy as np
import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# Magnitude-preserving primitives (from EDM2 toy_example.py)

def normalize(x, dim=None, eps=1e-4):
    if dim is None:
        dim = list(range(1, x.ndim))
    norm = torch.linalg.vector_norm(x, dim=dim, keepdim=True, dtype=torch.float32)
    norm = torch.add(eps, norm, alpha=np.sqrt(norm.numel() / x.numel()))
    return x / norm.to(x.dtype)


class MPSiLU(nn.Module):
    def forward(self, x):
        return torch.nn.functional.silu(x) / 0.596


class MPLinear(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_dim, in_dim))

    def forward(self, x):
        if self.training:
            with torch.no_grad():
                self.weight.copy_(normalize(self.weight))
        w = normalize(self.weight) / np.sqrt(self.weight[0].numel())
        return x @ w.t()


# ---------------------------------------------------------------------------
# Conditional 2D denoiser

class CondToyModel(nn.Module):
    """Conditional 2D denoiser following EDM2 ToyModel architecture.

    Outputs scalar logp; score obtained via autograd.
    Supports class conditioning with null label for classifier-free guidance.

    The null label is represented as index ``num_classes`` (one past the last
    real class).
    """

    def __init__(self, in_dim=2, num_layers=4, hidden_dim=64, sigma_data=1.8,
                 num_classes=16, cond_embed_dim=8):
        super().__init__()
        self.sigma_data = sigma_data
        self.num_classes = num_classes
        self.cond_embed_dim = cond_embed_dim

        # Class embeddings: num_classes real + 1 null
        self.class_embed = nn.Embedding(num_classes + 1, cond_embed_dim)
        nn.init.normal_(self.class_embed.weight, std=0.02)
        # Null embedding initialised to zero
        with torch.no_grad():
            self.class_embed.weight[-1].zero_()

        # Network: input = [x_scaled(2), log_sigma(1), ones(1), cond_embed]
        input_dim = in_dim + 2 + cond_embed_dim
        self.layers = nn.Sequential()
        self.layers.append(MPLinear(input_dim, hidden_dim))
        for _ in range(num_layers):
            self.layers.append(MPSiLU())
            self.layers.append(MPLinear(hidden_dim, hidden_dim))
        self.gain = nn.Parameter(torch.zeros([]))

    def forward(self, x, sigma=0, c=None):
        """
        Args:
            x: (batch, 2) sample positions.
            sigma: scalar or (batch,) noise level.
            c: (batch,) int class labels in {0..num_classes-1}, or num_classes
               for null.  If None, all-null is used.

        Returns:
            logp: (batch,) unnormalised log-probability.
        """
        sigma = (torch.as_tensor(sigma, dtype=torch.float32, device=x.device)
                 .broadcast_to(x.shape[:-1]).unsqueeze(-1))

        if c is None:
            c = torch.full((x.shape[0],), self.num_classes,
                           dtype=torch.long, device=x.device)
        c_embed = self.class_embed(c)  # (batch, cond_embed_dim)

        x_scaled = x / (self.sigma_data ** 2 + sigma ** 2).sqrt()
        inp = torch.cat([x_scaled, sigma.log() / 4, torch.ones_like(sigma),
                         c_embed], dim=-1)

        y = self.layers(inp)
        logp = ((y ** 2).mean(-1) * self.gain / sigma.squeeze(-1)
                - 0.5 * (x_scaled ** 2).sum(-1))
        return logp

    def logp(self, x, sigma=0, c=None):
        return self(x, sigma, c)

    def pdf(self, x, sigma=0, c=None):
        lp = self.logp(x, sigma, c)
        return (lp - lp.max()).exp()

    def score(self, x, sigma=0, c=None, graph=False):
        x = x.detach().requires_grad_(True)
        lp = self.logp(x, sigma, c)
        s = torch.autograd.grad(outputs=[lp.sum()], inputs=[x],
                                create_graph=graph)[0]
        return s


# ---------------------------------------------------------------------------
# One-step student generator

class StudentGenerator(nn.Module):
    """One-step generator: z ~ N(0, sigma_gen² I) + class label → x_gen (2D).

    Args:
        in_dim: Input/output dimension (2 for 2D toy).
        num_layers: Number of hidden MPSiLU+MPLinear blocks.
        hidden_dim: Width of hidden layers.
        num_classes: Number of real classes (no null needed).
        cond_embed_dim: Class embedding dimension.
    """

    def __init__(self, in_dim=2, num_layers=4, hidden_dim=64,
                 num_classes=16, cond_embed_dim=8):
        super().__init__()
        self.class_embed = nn.Embedding(num_classes, cond_embed_dim)
        nn.init.normal_(self.class_embed.weight, std=0.02)

        input_dim = in_dim + cond_embed_dim
        self.layers = nn.Sequential()
        self.layers.append(MPLinear(input_dim, hidden_dim))
        for _ in range(num_layers):
            self.layers.append(MPSiLU())
            self.layers.append(MPLinear(hidden_dim, hidden_dim))
        self.out = MPLinear(hidden_dim, in_dim)

    def forward(self, z, c):
        """
        Args:
            z: (batch, in_dim) input noise.
            c: (batch,) int class labels in {0..num_classes-1}.

        Returns:
            x_gen: (batch, in_dim) generated samples.
        """
        c_embed = self.class_embed(c)
        inp = torch.cat([z, c_embed], dim=-1)
        h = self.layers(inp)
        return self.out(h)


# ---------------------------------------------------------------------------
# EDM sampling ODE (Heun's 2nd-order, adapted from EDM2 do_sample)

def sample_edm(net, num_samples, sigma_max=5.0, sigma_min=0.002,
               num_steps=32, rho=7, c=None, device='cpu'):
    """Generate samples via the EDM probability-flow ODE.

    Args:
        net: Model with a ``score(x, sigma, c)`` method.
        num_samples: Number of samples to generate.
        sigma_max / sigma_min / num_steps / rho: ODE schedule parameters.
        c: (num_samples,) class labels or None for unconditional.
        device: Torch device.

    Returns:
        x: (num_samples, 2) generated samples.
    """
    # Time-step discretisation
    steps = torch.arange(num_steps, dtype=torch.float32, device=device)
    t_steps = (sigma_max ** (1 / rho)
               + steps / (num_steps - 1)
               * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    t_steps = torch.cat([t_steps, torch.zeros_like(t_steps[:1])])

    def denoise(x, sigma):
        # score() uses autograd internally, so we need grad enabled
        with torch.enable_grad():
            score = net.score(x, sigma, c=c)
        return x + score.detach() * (sigma ** 2)

    x = torch.randn(num_samples, 2, device=device) * sigma_max

    with torch.no_grad():
        for i, (t_cur, t_next) in enumerate(zip(t_steps[:-1], t_steps[1:])):
            d_cur = (x - denoise(x, t_cur)) / t_cur
            x_next = x + (t_next - t_cur) * d_cur

            if i < num_steps - 1:
                d_prime = (x_next - denoise(x_next, t_next)) / t_next
                x_next = x + (t_next - t_cur) * (0.5 * d_cur + 0.5 * d_prime)

            x = x_next
    return x
