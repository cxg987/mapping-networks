"""End-to-end MNIST demo for Mapping Networks (SLVT).

Trains a Mapping Network that *generates* all weights of a frozen CNN target
from a small trainable latent vector, and reports the headline claim: matching
the target's accuracy with ~hundreds-of-x fewer trainable parameters.

Usage:
    python scripts/run_mnist.py --latent-dim 2048 --epochs 5
"""
import argparse
import sys
import os

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapnet.targets import CNN1, CNN2, num_params, param_spec
from mapnet.mapping import MappingNetwork
from mapnet.losses import MappingLoss
from mapnet.train import SLVTTrainer
from mapnet.data import load_mnist
from mapnet.checkpoint import save_checkpoint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", choices=["cnn1", "cnn2"], default="cnn2")
    ap.add_argument("--dataset", choices=["mnist", "fmnist"], default="mnist")
    ap.add_argument("--latent-dim", type=int, default=2048)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--alpha", type=float, default=1e-2)
    ap.add_argument("--limit-train", type=int, default=0, help="subset for quick runs")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-dir", default="checkpoints",
                    help="directory to write trained checkpoints into (both formats)")
    ap.add_argument("--no-save", action="store_true", help="skip saving checkpoints")
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    print(f"loading {args.dataset} ...")
    train_ds, test_ds = load_mnist(dataset=args.dataset)
    if args.limit_train:
        train_ds.images = train_ds.images[: args.limit_train]
        train_ds.labels = train_ds.labels[: args.limit_train]
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False)

    TargetCls = {"cnn1": CNN1, "cnn2": CNN2}[args.target]
    target = TargetCls(num_classes=10, in_channels=1).freeze()
    spec = param_spec(target)
    P = num_params(target)

    mn = MappingNetwork(spec, latent_dim=args.latent_dim, alpha=args.alpha, seed=args.seed)
    loss_fn = MappingLoss(sigma=0.05)
    trainer = SLVTTrainer(target, mn, loss_fn, lr=args.lr, device=args.device)

    n_train = trainer.trainable_params()
    print(f"target {args.target}: P={P:,} params (frozen)")
    print(f"mapping trainable params: {n_train:,}")
    print(f"reduction: {P / n_train:.1f}x fewer trainable params")
    print("-" * 60)

    trainer.fit(train_loader, epochs=args.epochs, log_every=100, val_loader=test_loader)

    acc = trainer.evaluate(test_loader)
    print("=" * 60)
    print(f"FINAL  target={args.target} dataset={args.dataset}")
    print(f"  target P (frozen)      : {P:,}")
    print(f"  mapping trainable      : {n_train:,}  ({P / n_train:.0f}x reduction)")
    print(f"  test accuracy          : {acc * 100:.2f}%")

    if not args.no_save:
        os.makedirs(args.save_dir, exist_ok=True)
        stem = f"{args.dataset}_{args.target}"
        full_path = os.path.join(args.save_dir, f"{stem}_full.pt")
        compact_path = os.path.join(args.save_dir, f"{stem}_compact.pt")
        extra = {"dataset": args.dataset, "test_acc": float(acc), "epochs": args.epochs}
        save_checkpoint(full_path, target, mn, fmt="full", meta=extra)
        save_checkpoint(compact_path, target, mn, fmt="compact", meta=extra)
        full_mb = os.path.getsize(full_path) / 1024**2
        compact_kb = os.path.getsize(compact_path) / 1024
        print("-" * 60)
        print(f"  saved full     -> {full_path}  ({full_mb:.0f} MB)")
        print(f"  saved compact  -> {compact_path}  ({compact_kb:.0f} KB)")


if __name__ == "__main__":
    main()
