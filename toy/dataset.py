"""Ring16 Gaussian-mixture dataset and score helpers."""

import math

import numpy as np
import torch


DEFAULT_SIGMA_DATA = 0.15
DEFAULT_RING_RADIUS = 2.5
RING_K_VALUES = (2, 4, 8, 16)


class GaussianMixture(torch.nn.Module):
    """Mixture of Gaussians with isotropic heat-diffusion smoothing."""

    def __init__(self, phi, mu, sigma, sample_lut_size=64 << 10):
        super().__init__()
        self.register_buffer(
            "phi",
            torch.tensor(np.asarray(phi) / np.sum(phi), dtype=torch.float32),
        )
        self.register_buffer("mu", torch.tensor(np.asarray(mu), dtype=torch.float32))
        covariance = np.asarray(sigma, dtype=np.float32)
        self.register_buffer("Sigma", torch.tensor(covariance))

        eigenvalues, eigenvectors = torch.linalg.eigh(self.Sigma)
        self.register_buffer("_L", eigenvalues)
        self.register_buffer("_Q", eigenvectors)

        self.register_buffer("_sample_lut", torch.zeros(sample_lut_size, dtype=torch.int64))
        phi_ranges = (
            torch.cat([torch.zeros_like(self.phi[:1]), self.phi.cumsum(0)])
            * sample_lut_size
            + 0.5
        ).to(torch.int32)
        for idx, (begin, end) in enumerate(zip(phi_ranges[:-1], phi_ranges[1:])):
            self._sample_lut[begin:end] = idx

    def _eval(self, x, sigma=0):
        eigenvalues = self._L + sigma[..., None, None].square()
        determinant = eigenvalues.prod(-1)
        offset = self.mu - x[..., None, :]
        precision_offset = torch.einsum(
            "...ij,...j,...kj,...k->...i",
            self._Q,
            1 / eigenvalues,
            self._Q,
            offset,
        )
        normalization = self.phi / (
            ((2 * np.pi) ** x.shape[-1]) * determinant
        ).sqrt()
        weights = normalization * (
            -0.5 * torch.einsum("...i,...i->...", offset, precision_offset)
        ).exp()
        return precision_offset, weights

    def pdf(self, x, sigma=0, max_batch_size=1 << 14):
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).broadcast_to(
            x.shape[:-1]
        )
        x_batches = x.flatten(0, -2).split(max_batch_size)
        sigma_batches = sigma.flatten().split(max_batch_size)
        pdf_batches = [
            self._eval(x_batch, sigma_batch)[1].sum(-1)
            for x_batch, sigma_batch in zip(x_batches, sigma_batches)
        ]
        return torch.cat(pdf_batches).reshape(x.shape[:-1])

    def logp(self, x, sigma=0, max_batch_size=1 << 14):
        return self.pdf(x, sigma, max_batch_size).log()

    def score(self, x, sigma=0, eps=1e-30):
        sigma = torch.as_tensor(sigma, dtype=torch.float32, device=x.device).broadcast_to(
            x.shape[:-1]
        )
        precision_offset, weights = self._eval(x, sigma)
        weights = weights[..., None]
        denominator = weights.sum(-2).clamp_min(eps)
        return (weights * precision_offset).sum(-2) / denominator

    def sample(self, shape, sigma=0, generator=None):
        if isinstance(shape, int):
            shape = (shape,)
        sigma = torch.as_tensor(
            sigma, dtype=torch.float32, device=self.mu.device
        ).broadcast_to(shape)
        indices = self._sample_lut[
            torch.randint(
                len(self._sample_lut),
                size=sigma.shape,
                device=sigma.device,
                generator=generator,
            )
        ]
        eigenvalues = self._L[indices] + sigma[..., None].square()
        noise = torch.randn(eigenvalues.shape, device=sigma.device, generator=generator)
        rotated = torch.einsum(
            "...ij,...j,...kj,...k->...i",
            self._Q[indices],
            eigenvalues.sqrt(),
            self._Q[indices],
            noise,
        )
        return rotated + self.mu[indices]


def make_label_map(K, num_modes=16):
    """Assign contiguous Ring16 modes to K classes."""
    K = int(K)
    num_modes = int(num_modes)
    if num_modes != 16:
        raise ValueError("This public dataset supports exactly 16 ring modes")
    if K not in RING_K_VALUES:
        raise ValueError(f"K must be one of {RING_K_VALUES}, got {K}")
    return np.arange(num_modes, dtype=np.int64) // (num_modes // K)


class LabeledToyGMM:
    """Shared implementation for labelled 2-D Gaussian mixtures."""

    default_model_sigma_data = None

    def __init__(
        self,
        *,
        centers,
        label_map,
        sigma_data,
        dataset_name,
        dataset_kwargs,
        device="cpu",
    ):
        self.dataset_name = dataset_name
        self.dataset_kwargs = dict(dataset_kwargs)
        self.device = torch.device(device)
        self.centers = np.asarray(centers, dtype=np.float32)
        self.label_map = np.asarray(label_map, dtype=np.int64)

        if self.centers.ndim != 2 or self.centers.shape[1] != 2:
            raise ValueError("centers must have shape (num_modes, 2)")
        if self.label_map.shape != (len(self.centers),):
            raise ValueError("label_map must have shape (num_modes,)")

        self.M = len(self.centers)
        self.num_modes = self.M
        self.K = int(self.label_map.max()) + 1
        self.num_classes = self.K
        self.sigma_data = float(sigma_data)

        self.class_to_mode_indices = [
            np.where(self.label_map == c)[0].astype(np.int64)
            for c in range(self.K)
        ]
        self.class_mode_centers_np = [
            self.centers[indices] for indices in self.class_to_mode_indices
        ]

        covariance = np.array(
            [self.sigma_data**2 * np.eye(2) for _ in range(self.M)],
            dtype=np.float32,
        )
        self.uncond_gmm = GaussianMixture(
            np.ones(self.M, dtype=np.float32) / self.M,
            self.centers,
            covariance,
        ).to(self.device)

        self.cond_gmms = {}
        for c in range(self.K):
            centers_c = self.class_mode_centers_np[c]
            covariance_c = np.array(
                [self.sigma_data**2 * np.eye(2) for _ in range(len(centers_c))],
                dtype=np.float32,
            )
            self.cond_gmms[c] = GaussianMixture(
                np.ones(len(centers_c), dtype=np.float32) / len(centers_c),
                centers_c,
                covariance_c,
            ).to(self.device)

        self._centers_t = torch.tensor(
            self.centers, dtype=torch.float32, device=self.device
        )
        self._label_map_t = torch.tensor(
            self.label_map, dtype=torch.int64, device=self.device
        )
        self._class_to_mode_indices_t = [
            torch.tensor(indices, dtype=torch.int64, device=self.device)
            for indices in self.class_to_mode_indices
        ]

        self._plot_extent = float(np.abs(self.centers).max())
        if self.default_model_sigma_data is None:
            center_mean = self.centers.mean(axis=0, keepdims=True)
            center_variance = float(((self.centers - center_mean) ** 2).mean())
            self.default_model_sigma_data = math.sqrt(
                center_variance + self.sigma_data**2
            )

        self.dataset_slug = dataset_slug(self.dataset_name, **self.dataset_kwargs)
        self.dataset_label = dataset_label(self.dataset_name, **self.dataset_kwargs)

    def get_view_size(self, pad=1.0):
        return self._plot_extent + float(pad)

    def sample(self, n):
        mode_ids = torch.randint(self.M, (n,), device=self.device)
        x0 = self._centers_t[mode_ids] + torch.randn(
            n, 2, device=self.device
        ) * self.sigma_data
        return x0, mode_ids, self._label_map_t[mode_ids]

    def assign_modes(self, x):
        return torch.cdist(x, self._centers_t).argmin(dim=1)

    def assign_classes(self, x):
        return self._label_map_t[self.assign_modes(x)]

    def get_class_mode_centers(self, c):
        return self._centers_t[self._class_to_mode_indices_t[int(c)]]

    def uncond_pdf(self, x, sigma=0):
        return self.uncond_gmm.pdf(x, sigma=sigma)

    def uncond_logp(self, x, sigma=0):
        return self.uncond_gmm.logp(x, sigma=sigma)

    def uncond_score(self, x, sigma=0):
        return self.uncond_gmm.score(x, sigma=sigma)

    def cond_pdf(self, x, c, sigma=0):
        return self.cond_gmms[int(c)].pdf(x, sigma=sigma)

    def cond_logp(self, x, c, sigma=0):
        return self.cond_gmms[int(c)].logp(x, sigma=sigma)

    def cond_score(self, x, c, sigma=0):
        return self.cond_gmms[int(c)].score(x, sigma=sigma)

    def ca_field(self, x, c, sigma=0):
        return self.cond_score(x, c, sigma=sigma) - self.uncond_score(
            x, sigma=sigma
        )

    def to(self, device):
        self.device = torch.device(device)
        self.uncond_gmm = self.uncond_gmm.to(device)
        self.cond_gmms = {
            c: gmm.to(device) for c, gmm in self.cond_gmms.items()
        }
        self._centers_t = self._centers_t.to(device)
        self._label_map_t = self._label_map_t.to(device)
        self._class_to_mode_indices_t = [
            indices.to(device) for indices in self._class_to_mode_indices_t
        ]
        return self


class Ring16GMM(LabeledToyGMM):
    """Sixteen isotropic Gaussian modes on a ring."""

    def __init__(
        self,
        K=16,
        grouping="contiguous",
        R=DEFAULT_RING_RADIUS,
        sigma_data=DEFAULT_SIGMA_DATA,
        device="cpu",
    ):
        if grouping != "contiguous":
            raise ValueError("This public pipeline supports contiguous grouping only")
        self.R = float(R)
        self.default_model_sigma_data = self.R / np.sqrt(2)
        angles = 2 * np.pi * np.arange(16) / 16
        centers = np.stack(
            [self.R * np.cos(angles), self.R * np.sin(angles)], axis=-1
        )
        super().__init__(
            centers=centers,
            label_map=make_label_map(K),
            sigma_data=sigma_data,
            dataset_name="ring16",
            dataset_kwargs={
                "K": int(K),
                "grouping": "contiguous",
                "R": float(R),
                "sigma_data": float(sigma_data),
            },
            device=device,
        )


def dataset_slug(dataset_name, **kwargs):
    if dataset_name != "ring16":
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")
    slug = f"K{int(kwargs['K'])}_{kwargs['grouping']}"
    if float(kwargs.get("R", DEFAULT_RING_RADIUS)) != DEFAULT_RING_RADIUS:
        slug += f"_R{kwargs['R']:g}"
    if float(kwargs.get("sigma_data", DEFAULT_SIGMA_DATA)) != DEFAULT_SIGMA_DATA:
        slug += f"_sd{kwargs['sigma_data']:g}"
    return slug


def dataset_label(dataset_name, **kwargs):
    if dataset_name != "ring16":
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")
    return f"Ring16 K={int(kwargs['K'])} contiguous"


def normalize_dataset_config(dataset_name="ring16", **kwargs):
    if dataset_name != "ring16":
        raise ValueError(f"Unsupported dataset_name: {dataset_name}")
    config = {
        "dataset_name": "ring16",
        "K": int(kwargs.get("K", 16)),
        "grouping": kwargs.get("grouping", "contiguous"),
        "R": float(kwargs.get("R", DEFAULT_RING_RADIUS)),
        "sigma_data": float(kwargs.get("sigma_data", DEFAULT_SIGMA_DATA)),
    }
    if config["grouping"] != "contiguous":
        raise ValueError("This public pipeline supports contiguous grouping only")
    if config["K"] not in RING_K_VALUES:
        raise ValueError(f"K must be one of {RING_K_VALUES}, got {config['K']}")
    config["dataset_kwargs"] = {
        key: value
        for key, value in config.items()
        if key not in {"dataset_name", "dataset_kwargs"}
    }
    config["dataset_slug"] = dataset_slug(
        config["dataset_name"], **config["dataset_kwargs"]
    )
    config["dataset_label"] = dataset_label(
        config["dataset_name"], **config["dataset_kwargs"]
    )
    config["num_classes"] = config["K"]
    return config


def build_dataset(dataset_name="ring16", device="cpu", **kwargs):
    config = normalize_dataset_config(dataset_name, **kwargs)
    return Ring16GMM(device=device, **config["dataset_kwargs"])


def dataset_config_from_checkpoint(config):
    if "dataset_name" in config:
        if config["dataset_name"] != "ring16":
            raise ValueError("Checkpoint is not a Ring16 checkpoint")
        kwargs = config.get("dataset_kwargs")
        if kwargs is None:
            excluded = {"dataset_name", "dataset_slug", "dataset_label", "num_classes"}
            kwargs = {key: value for key, value in config.items() if key not in excluded}
        return normalize_dataset_config("ring16", **kwargs)

    return normalize_dataset_config(
        "ring16",
        K=config.get("K", 16),
        grouping=config.get("grouping", "contiguous"),
        R=config.get("R", DEFAULT_RING_RADIUS),
        sigma_data=config.get("data_sigma_data", DEFAULT_SIGMA_DATA),
    )


def build_dataset_from_config(config, device="cpu"):
    dataset_config = dataset_config_from_checkpoint(config)
    return build_dataset(
        dataset_config["dataset_name"],
        device=device,
        **dataset_config["dataset_kwargs"],
    )
