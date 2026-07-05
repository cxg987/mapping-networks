"""Online inference from a trained Mapping Networks checkpoint.

Loads a checkpoint (either the ``full`` or ``compact`` format — the format is
read from the file, no flag needed), materialises the target CNN's weights once,
then runs feed-forward inference on MNIST.

Examples
--------
    # evaluate a saved checkpoint on the full MNIST test set
    python scripts/infer_mnist.py --checkpoint checkpoints/mnist_cnn2_compact.pt

    # single-image latency demo + a few sample predictions
    python scripts/infer_mnist.py --checkpoint checkpoints/mnist_cnn2_full.pt --demo

    # verify the full and compact checkpoints are numerically identical
    python scripts/infer_mnist.py --checkpoint checkpoints/mnist_cnn2_full.pt \
        --compare checkpoints/mnist_cnn2_compact.pt
"""
import argparse
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapnet.checkpoint import MappingInference, load_checkpoint
from mapnet.data import load_mnist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True, help="path to a .pt checkpoint")
    ap.add_argument("--dataset", choices=["mnist", "fmnist"], default=None,
                    help="override; defaults to the checkpoint's own dataset")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--demo", action="store_true",
                    help="show single-image predictions + per-image latency")
    ap.add_argument("--compare", default=None,
                    help="second checkpoint to check numerical equivalence against")
    args = ap.parse_args()

    print(f"loading checkpoint: {args.checkpoint}")
    infer = MappingInference.from_checkpoint(args.checkpoint, device=args.device)
    meta = infer.meta
    dataset = args.dataset or meta.get("dataset", "mnist")
    print(f"  format       : {meta['format']}")
    print(f"  target       : {meta['target']}  (P={meta['num_target_params']:,})")
    print(f"  latent_dim   : {meta['latent_dim']}   seed: {meta['seed']}")
    print(f"  trainable    : {meta['num_trainable']:,}")
    if "test_acc" in meta:
        print(f"  stored acc   : {meta['test_acc']*100:.2f}%  (dataset={dataset})")
    print("-" * 60)

    _, test_ds = load_mnist(dataset=dataset)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    # --- full test-set accuracy (weights generated once, reused) ---------
    t0 = time.time()
    acc = infer.evaluate(test_loader)
    dt = time.time() - t0
    print(f"test accuracy  : {acc*100:.2f}%  over {len(test_ds):,} images "
          f"in {dt:.1f}s ({len(test_ds)/dt:.0f} img/s)")

    # --- optional: verify two checkpoints are numerically identical ------
    if args.compare:
        print("-" * 60)
        print(f"comparing against: {args.compare}")
        other = MappingInference.from_checkpoint(args.compare, device=args.device)
        # compare generated weights tensor-by-tensor
        max_diff = 0.0
        for k in infer.theta:
            d = (infer.theta[k] - other.theta[k]).abs().max().item()
            max_diff = max(max_diff, d)
        # compare predictions on the test set
        mism = tot = 0
        for x, y in test_loader:
            mism += (infer.predict(x).cpu() != other.predict(x).cpu()).sum().item()
            tot += y.numel()
        print(f"  max weight diff        : {max_diff:.3e}")
        print(f"  prediction mismatches  : {mism} / {tot}")
        print("  => identical" if max_diff < 1e-5 and mism == 0
              else "  => DIFFER (unexpected)")

    # --- optional: single-image online-inference demo --------------------
    if args.demo:
        print("-" * 60)
        print("single-image online inference (weights already materialised):")
        # warm up
        x0, _ = test_ds[0]
        infer.predict(x0.unsqueeze(0))
        lat = []
        for i in range(10):
            x, y = test_ds[i]
            t0 = time.time()
            proba = infer.predict_proba(x.unsqueeze(0))
            lat.append((time.time() - t0) * 1000)
            pred = int(proba.argmax(1))
            conf = float(proba.max())
            mark = "OK " if pred == int(y) else "XX "
            print(f"  {mark} img#{i}: true={int(y)} pred={pred} conf={conf:.3f}")
        print(f"  mean latency/img: {sum(lat)/len(lat):.2f} ms (device={args.device})")


if __name__ == "__main__":
    main()
