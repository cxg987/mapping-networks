"""MappingLoss (Sec. 2.3).

    L_map = L_task + lam_stab * L_stab + lam_smooth * L_smooth + lam_align * L_align   (Eq. 26)

The lambdas are *trainable* coefficients (Eq. 26 text) parameterised through
softplus so they stay positive. Components:

  * task      (Eq. 27): cross-entropy.
  * stability (Eq. 28): E[ || f(z+eps) - f(z) ||^2 ], eps ~ N(0, sigma^2 I).
  * smoothness(Eq. 29): || d M(z)/dz ||_F^2, Frobenius norm of the latent->param Jacobian.
  * alignment (Eq. 30): 1 - cos(z, mean_row(W_modulated)).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class MappingLoss(nn.Module):
    def __init__(self, sigma: float = 0.1, init_lambda: float = 0.01):
        super().__init__()
        self.sigma = sigma
        # raw params -> softplus -> positive lambdas (trainable, Eq. 26)
        raw = torch.log(torch.expm1(torch.tensor(float(init_lambda))))  # softplus^{-1}
        self.raw_stab = nn.Parameter(raw.clone())
        self.raw_smooth = nn.Parameter(raw.clone())
        self.raw_align = nn.Parameter(raw.clone())

    def lambdas(self) -> dict[str, torch.Tensor]:
        return {
            "stab": F.softplus(self.raw_stab),
            "smooth": F.softplus(self.raw_smooth),
            "align": F.softplus(self.raw_align),
        }

    # --- individual components ------------------------------------------------
    def task_loss(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(logits, labels)

    def stability_loss(self, target, mn, x: torch.Tensor, sigma: float | None = None):
        """E[ || f_{theta(z+eps)}(x) - f_{theta(z)}(x) ||^2 ]  (Eq. 28)."""
        sigma = self.sigma if sigma is None else sigma
        theta = mn.generate()
        y = target.functional_forward(theta, x)
        if sigma == 0.0:
            return (y - y.detach()).pow(2).mean() * 0.0  # exactly zero, keeps graph dtype
        eps = torch.randn_like(mn.latent) * sigma
        theta_p = mn.generate_with_latent(mn.latent + eps)
        y_p = target.functional_forward(theta_p, x)
        return (y_p - y).pow(2).mean()

    def smoothness_loss(self, mn, n_probes: int = 1) -> torch.Tensor:
        """|| d theta_hat / d z ||_F^2  (Eq. 29).

        The Jacobian J = d theta_hat/d z is (P x d) with P ~ 1e5, so we never
        materialise it. We use the Hutchinson identity
            ||J||_F^2 = E_v[ ||J v||^2 ],   v ~ N(0, I_d),
        estimating each ||J v|| with a single forward-mode JVP (O(P) memory,
        differentiable). This is exact in expectation for any activation.
        """
        z = mn.latent
        acc = z.new_zeros(())
        for _ in range(n_probes):
            v = torch.randn_like(z)
            _, jv = torch.func.jvp(mn.project_from, (z,), (v,))
            # mean (not sum) over the P outputs: keeps the penalty O(1) in P, so
            # one trainable lambda can balance it against the task loss instead
            # of the O(P) raw norm swamping everything.
            acc = acc + jv.pow(2).mean()
        return acc / n_probes

    def alignment_loss(self, mn) -> torch.Tensor:
        """1 - cos(z, mean_row(W_modulated))  (Eq. 30)."""
        z = mn.latent
        wbar = mn.modulated_weight_rowmean()
        cos = F.cosine_similarity(z, wbar, dim=0)
        return 1.0 - cos

    # --- combined -------------------------------------------------------------
    def forward(self, target, mn, logits, labels, x):
        lam = self.lambdas()
        task = self.task_loss(logits, labels)
        stab = self.stability_loss(target, mn, x)
        smooth = self.smoothness_loss(mn)
        align = self.alignment_loss(mn)
        total = task + lam["stab"] * stab + lam["smooth"] * smooth + lam["align"] * align
        parts = {
            "task": task.detach(),
            "stab": stab.detach(),
            "smooth": smooth.detach(),
            "align": align.detach(),
            "total": total.detach(),
        }
        return total, parts
