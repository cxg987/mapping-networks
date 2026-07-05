"""Training loops for Mapping Networks (Sec. 2.4).

SLVT (Single Latent Vector Training): one MappingNetwork generates *all* of the
target network's parameters from one latent vector. Only the mapping network's
parameters (latent + alpha) and the loss's trainable lambdas are optimized; the
target network is frozen and used for feed-forward only (Sec. 2.2.4).
"""
from __future__ import annotations

import torch


class SLVTTrainer:
    def __init__(self, target, mapping, loss_fn, lr: float = 1e-3, device: str = "cpu"):
        self.target = target.to(device)
        self.mapping = mapping.to(device)
        self.loss_fn = loss_fn.to(device)
        self.device = device
        # optimize mapping params + trainable loss lambdas; never the target.
        params = [p for p in self.mapping.parameters() if p.requires_grad]
        params += [p for p in self.loss_fn.parameters() if p.requires_grad]
        self.opt = torch.optim.Adam(params, lr=lr)

    def trainable_params(self) -> int:
        n = sum(p.numel() for p in self.mapping.parameters() if p.requires_grad)
        n += sum(p.numel() for p in self.loss_fn.parameters() if p.requires_grad)
        return n

    def step(self, x: torch.Tensor, y: torch.Tensor) -> dict:
        x, y = x.to(self.device), y.to(self.device)
        self.opt.zero_grad(set_to_none=True)
        theta = self.mapping.generate()
        logits = self.target.functional_forward(theta, x)
        total, parts = self.loss_fn(self.target, self.mapping, logits, y, x)
        total.backward()
        self.opt.step()
        return parts

    @torch.no_grad()
    def evaluate(self, loader) -> float:
        """Top-1 accuracy over a data loader using the currently generated params."""
        self.mapping.eval()
        theta = self.mapping.generate()
        correct = total = 0
        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            logits = self.target.functional_forward(theta, x)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
        self.mapping.train()
        return correct / max(total, 1)

    def fit(self, loader, epochs: int = 1, log_every: int = 100, val_loader=None):
        history = []
        for ep in range(epochs):
            for i, (x, y) in enumerate(loader):
                parts = self.step(x, y)
                if log_every and i % log_every == 0:
                    msg = f"epoch {ep} step {i} " + " ".join(
                        f"{k}={v.item():.4f}" for k, v in parts.items()
                    )
                    print(msg)
            if val_loader is not None:
                acc = self.evaluate(val_loader)
                print(f"epoch {ep} val_acc={acc:.4f}")
                history.append(acc)
        return history
