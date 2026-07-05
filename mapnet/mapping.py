"""MappingNetwork: generate a target network's parameters from a latent vector.

Implements the SLVT mapping of the paper (Sec. 2.2) and the modulated form of
Theorem 2 (``omega(z) = omega_0 + M(z)``).

Architecture
------------
* **Trainable latent vector** ``z`` of dim ``d`` (Sec. 2.2.1).
* **Fixed orthogonally-initialised mapping weights** ``W`` of shape ``(P, d)``,
  stored as a buffer (Sec. 2.2.2). The orthogonal projection ``W z`` is
  zero-mean across outputs, which matches the statistics of real trained
  weights — unlike the literal scalar reading of Eq. 20, which collapses to a
  single shared DC offset ``alpha*||z||^2`` that drowns the per-output signal.
* **Modulation** ``M(z) = omega_0 + B z`` (Theorem 2). We realise the affine
  modulation of the fixed mapping weights as a **per-layer trainable gain**
  ``g_l`` (and optional bias) applied to each layer's projected block. This is
  the cheap, non-degenerate instance of an affine transform of the fixed
  weights and is what gives ``z`` real influence over each layer's weight
  *pattern* (direction from ``W z``) and *scale* (from ``g_l``).
* **Per-layer init scaling**: each layer's projected block is normalised to unit
  std and rescaled to a fan-in (He) target, so generated weights start at a
  sensible magnitude per layer instead of one global tiny scale.
* **Deterministic slice + reshape** of ``theta_hat`` into each target tensor
  (Eq. 22/23, Sec. 2.2.3).

Only ``z`` and the per-layer gains/biases are trainable; ``W`` is a fixed buffer,
so the trainable parameter count is ``d + O(L)``, far below the target's ``P``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class MappingNetwork(nn.Module):
    def __init__(
        self,
        spec: list[tuple[str, torch.Size]],
        latent_dim: int = 64,
        alpha: float = 1e-2,  # kept for API compat; initial gain perturbation scale
        activation: str = "identity",
        seed: int | None = None,
    ):
        super().__init__()
        self.spec = list(spec)
        self.latent_dim = latent_dim
        self.total = int(sum(_numel(shape) for _, shape in self.spec))
        # remembered so a checkpoint can reconstruct this exact network (esp. the
        # compact format, which regenerates the fixed W from ``seed``).
        self.seed = seed
        self.activation_name = activation

        gen = torch.Generator().manual_seed(seed) if seed is not None else None

        # --- trainable latent vector z (Sec. 2.2.1), non-degenerate init ---
        z0 = (torch.randn(latent_dim, generator=gen) if gen is not None
              else torch.randn(latent_dim)) * 0.1
        self.latent = nn.Parameter(z0)

        # --- fixed orthogonally-initialised mapping weights (Sec. 2.2.2) ---
        W = torch.empty(self.total, latent_dim)
        _orthogonal_(W, gen)
        self.register_buffer("W", W)

        self._act = _ACTIVATIONS[activation]

        # precompute slice offsets and per-layer fan-in target std (Eq. 22/23)
        self._offsets: list[tuple[str, torch.Size, int, int]] = []
        target_std: list[float] = []
        idx = 0
        for name, shape in self.spec:
            n = int(_numel(shape))
            self._offsets.append((name, shape, idx, idx + n))
            target_std.append(_init_std(name, shape))
            idx += n
        self.register_buffer("_target_std", torch.tensor(target_std))

        # --- per-layer affine modulation M(z): trainable gain + bias ---
        L = len(self.spec)
        self.gain = nn.Parameter(torch.ones(L))
        self.bias = nn.Parameter(torch.zeros(L))
        self.alpha = float(alpha)

    # --- core projection --------------------------------------------------
    def project_from(self, z: torch.Tensor) -> torch.Tensor:
        """Generate the flat ``theta_hat`` from a latent ``z``.

        Per layer ``l``: take the orthogonal projection block ``(W z)_l``,
        normalise to unit std, then apply the affine modulation
        ``g_l * block + b_l`` scaled to the layer's fan-in target std.
        """
        proj = self.W @ z
        proj = self._act(proj)
        out = proj.new_empty(self.total)
        for k, (_, _, lo, hi) in enumerate(self._offsets):
            block = proj[lo:hi]
            block = block / (block.std() + 1e-8)  # unit std -> z controls pattern
            block = block * (self._target_std[k] * self.gain[k]) + self.bias[k]
            out[lo:hi] = block
        return out

    def project(self) -> torch.Tensor:
        return self.project_from(self.latent)

    def _split(self, theta_hat: torch.Tensor) -> dict[str, torch.Tensor]:
        return {name: theta_hat[lo:hi].reshape(shape)
                for name, shape, lo, hi in self._offsets}

    def generate(self) -> dict[str, torch.Tensor]:
        """Slice+reshape theta_hat into a param dict matching the target spec."""
        return self._split(self.project())

    def generate_with_latent(self, z: torch.Tensor) -> dict[str, torch.Tensor]:
        """Generate params from an arbitrary latent (used by the stability loss)."""
        return self._split(self.project_from(z))

    def modulated_weight_rowmean(self) -> torch.Tensor:
        """Row-wise mean of the z-modulated mapping weights (W_m bar, Eq. 30).

        Gives a length-d vector aligned with z; here the fixed projection's
        column means modulated by the mean per-layer gain.
        """
        return self.W.mean(dim=0) * self.gain.mean()

    @property
    def trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _numel(shape: torch.Size) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _init_std(name: str, shape: torch.Size) -> float:
    """Fan-in (He-style) target std for a parameter tensor; small for biases."""
    if len(shape) >= 2:  # conv/linear weight: fan_in = prod of non-output dims
        fan_in = 1
        for s in shape[1:]:
            fan_in *= s
        return math.sqrt(2.0 / max(fan_in, 1))
    return 0.05  # biases / 1-D params: small nonzero scale


def _orthogonal_(tensor: torch.Tensor, gen: torch.Generator | None) -> torch.Tensor:
    """Orthogonal init for any (rows, cols) shape, deterministic given ``gen``."""
    rows, cols = tensor.shape
    flat = (torch.randn(rows, cols, generator=gen) if gen is not None
            else torch.randn(rows, cols))
    # QR needs rows >= cols for orthonormal columns; transpose the thin case.
    if rows >= cols:
        q, r = torch.linalg.qr(flat)
        q = q * torch.diagonal(r, 0).sign().unsqueeze(0)  # sign-fix -> deterministic
    else:
        q, r = torch.linalg.qr(flat.t())
        q = (q * torch.diagonal(r, 0).sign().unsqueeze(0)).t()
    with torch.no_grad():
        tensor.copy_(q[:rows, :cols])
    return tensor


_ACTIVATIONS = {
    "identity": lambda x: x,
    "tanh": torch.tanh,
}
