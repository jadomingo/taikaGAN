"""Train TaikaGAN.

    python train.py --data-a data/male --data-b data/female --out runs/taikagan

Each epoch writes losses.csv, a sample grid (real / translated / reconstructed,
for both directions) and a checkpoint; --resume continues from the latest one.
Both generators are exported as G_AB.weights.h5 and G_BA.weights.h5.
"""
import argparse
import csv
import math
import os
import time

import numpy as np
import tensorflow as tf
from PIL import Image

from cyclegan import CycleGAN
from data import folder_dataset


def to_uint8(batch):
    return ((np.asarray(batch) + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def sample_grid(gan, samples_a, samples_b):
    """Columns: one per sample image. Rows: A, A->B, A->B->A, B, B->A, B->A->B."""
    fake_b = gan.G_AB(samples_a, training=False)
    rec_a = gan.G_BA(fake_b, training=False)
    fake_a = gan.G_BA(samples_b, training=False)
    rec_b = gan.G_AB(fake_a, training=False)
    rows = [samples_a, fake_b, rec_a, samples_b, fake_a, rec_b]
    rows = [np.concatenate(list(to_uint8(r)), axis=1) for r in rows]
    return Image.fromarray(np.concatenate(rows, axis=0))


def fit(gan, ds_a, ds_b, steps_per_epoch, epochs, out_dir, samples_a, samples_b,
        resume=False, log_every=100):
    os.makedirs(os.path.join(out_dir, "samples"), exist_ok=True)
    epoch_var = tf.Variable(0, dtype=tf.int64)
    ckpt = gan.checkpoint(epoch=epoch_var)
    manager = tf.train.CheckpointManager(ckpt, os.path.join(out_dir, "checkpoints"), max_to_keep=3)
    if resume and manager.latest_checkpoint:
        ckpt.restore(manager.latest_checkpoint)
        print(f"resumed from {manager.latest_checkpoint} (epoch {int(epoch_var.numpy())})")

    log_path = os.path.join(out_dir, "losses.csv")
    write_header = not (resume and os.path.exists(log_path))
    pairs = iter(tf.data.Dataset.zip((ds_a, ds_b)))

    with open(log_path, "a" if resume else "w", newline="") as log_file:
        writer = None
        for epoch in range(int(epoch_var.numpy()), epochs):
            start, totals = time.time(), {}
            for step in range(steps_per_epoch):
                real_a, real_b = next(pairs)
                losses = gan.train_step(real_a, real_b)
                for k, v in losses.items():
                    totals[k] = totals.get(k, 0.0) + v
                if log_every and (step + 1) % log_every == 0:
                    print(f"  epoch {epoch + 1} step {step + 1}/{steps_per_epoch} "
                          + " ".join(f"{k}={v:.3f}" for k, v in losses.items()), flush=True)

            means = {k: v / steps_per_epoch for k, v in totals.items()}
            row = {"epoch": epoch + 1, "lr": float(gan.g_opt.learning_rate), **means}
            if writer is None:
                writer = csv.DictWriter(log_file, fieldnames=list(row))
                if write_header:
                    writer.writeheader()
            writer.writerow(row)
            log_file.flush()

            sample_grid(gan, samples_a, samples_b).save(
                os.path.join(out_dir, "samples", f"epoch_{epoch + 1:03d}.png"))
            epoch_var.assign(epoch + 1)
            manager.save()
            gan.export_generators(out_dir)
            print(f"epoch {epoch + 1}/{epochs} ({time.time() - start:.0f}s) "
                  + " ".join(f"{k}={v:.3f}" for k, v in means.items()), flush=True)
    return gan


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-a", required=True, help="folder of domain A images (e.g. male faces)")
    p.add_argument("--data-b", required=True, help="folder of domain B images (e.g. female faces)")
    p.add_argument("--out", default="runs/taikagan")
    p.add_argument("--size", type=int, default=128,
                   help="training resolution; 128 is plenty for face crops and ~4x cheaper than 256")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--decay-epochs", type=int, default=None,
                   help="epochs of linear LR decay at the end (default: half of --epochs)")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ngf", type=int, default=64)
    p.add_argument("--ndf", type=int, default=64)
    p.add_argument("--n-res", type=int, default=None, help="residual blocks (default 6 at <=128px, else 9)")
    p.add_argument("--lambda-cycle", type=float, default=10.0)
    p.add_argument("--lambda-identity", type=float, default=0.5, help="relative to --lambda-cycle")
    p.add_argument("--pool-size", type=int, default=50)
    p.add_argument("--n-samples", type=int, default=4)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    tf.keras.utils.set_random_seed(args.seed)
    ds_a, n_a = folder_dataset(args.data_a, args.size, args.batch_size, repeat=True)
    ds_b, n_b = folder_dataset(args.data_b, args.size, args.batch_size, repeat=True)
    steps = math.ceil(max(n_a, n_b) / args.batch_size)
    print(f"A: {n_a} images, B: {n_b} images, {steps} steps/epoch")

    samples_a = next(iter(folder_dataset(args.data_a, args.size, args.n_samples, augment=False, shuffle=False)[0]))
    samples_b = next(iter(folder_dataset(args.data_b, args.size, args.n_samples, augment=False, shuffle=False)[0]))

    gan = CycleGAN(
        size=args.size, ngf=args.ngf, ndf=args.ndf, n_res=args.n_res, lr=args.lr,
        lambda_cycle=args.lambda_cycle, lambda_identity=args.lambda_identity,
        pool_size=args.pool_size, steps_per_epoch=steps, epochs=args.epochs,
        decay_epochs=args.decay_epochs,
    )
    fit(gan, ds_a, ds_b, steps, args.epochs, args.out, samples_a, samples_b, resume=args.resume)


if __name__ == "__main__":
    main()
