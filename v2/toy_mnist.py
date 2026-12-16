"""Convergence check on a toy unpaired task where the right answer is known.

Domain A: red MNIST digits on near-black.  Domain B: navy digits on cream.
A and B are built from *disjoint* halves of the training set, so training is
genuinely unpaired. Because both domains are rendered from the same stroke
mask, every test digit has a ground-truth translation, and we can measure how
close G_AB(a) gets to the true b (and G_BA(b) to the true a).

Runs on CPU in a few minutes:   python toy_mnist.py --out runs/toy
"""
import argparse
import json
import os

import keras
import numpy as np
import tensorflow as tf

from cyclegan import CycleGAN
from train import fit

SIZE = 32
A_BG, A_FG = np.array([0.08, 0.05, 0.10]), np.array([0.90, 0.15, 0.20])  # red on near-black
B_BG, B_FG = np.array([0.96, 0.92, 0.80]), np.array([0.10, 0.15, 0.45])  # navy on cream


def render(masks, bg, fg):
    m = masks[..., None]
    img = bg * (1 - m) + fg * m  # [0, 1]
    return (img * 2 - 1).astype(np.float32)  # [-1, 1]


def load_masks():
    (x_train, _), (x_test, _) = keras.datasets.mnist.load_data()
    pad = lambda x: np.pad(x, ((0, 0), (2, 2), (2, 2))).astype(np.float32) / 255.0
    return pad(x_train), pad(x_test)


def l1_01(x, y):
    """Mean absolute error in [0, 1] pixel units."""
    return float(np.mean(np.abs(np.asarray(x) - np.asarray(y))) / 2)


def evaluate(gan, test_masks):
    """Errors over all pixels, and over stroke pixels only. Background is most of
    each image, so "output the average image" (the 2019 failure) scores well on
    the first and badly on the second."""
    a, b = render(test_masks, A_BG, A_FG), render(test_masks, B_BG, B_FG)
    fake_b = np.concatenate([gan.G_AB(a[i:i + 100], training=False) for i in range(0, len(a), 100)])
    fake_a = np.concatenate([gan.G_BA(b[i:i + 100], training=False) for i in range(0, len(b), 100)])
    mean_b = np.broadcast_to(b.mean(0), b.shape)
    stroke = test_masks > 0.5
    return {
        "A->B error vs ground truth": l1_01(fake_b, b),
        "B->A error vs ground truth": l1_01(fake_a, a),
        "A->B error, stroke pixels": l1_01(fake_b[stroke], b[stroke]),
        "B->A error, stroke pixels": l1_01(fake_a[stroke], a[stroke]),
        "baseline: do nothing (A vs B)": l1_01(a, b),
        "baseline: mean B image": l1_01(mean_b, b),
        "baseline: mean B image, strokes": l1_01(mean_b[stroke], b[stroke]),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="runs/toy")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--steps-per-epoch", type=int, default=250)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    keras.utils.set_random_seed(args.seed)

    train_masks, test_masks = load_masks()
    half = len(train_masks) // 2
    data_a = render(train_masks[:half], A_BG, A_FG)
    data_b = render(train_masks[half:], B_BG, B_FG)

    def stream(x):
        return (tf.data.Dataset.from_tensor_slices(x).shuffle(10_000).repeat()
                .batch(args.batch_size, drop_remainder=True).prefetch(tf.data.AUTOTUNE))

    gan = CycleGAN(size=SIZE, ngf=32, ndf=32, n_res=3, steps_per_epoch=args.steps_per_epoch,
                   epochs=args.epochs)
    before = evaluate(gan, test_masks[:1000])

    samples_a = render(test_masks[:8], A_BG, A_FG)
    samples_b = render(test_masks[8:16], B_BG, B_FG)
    fit(gan, stream(data_a), stream(data_b), args.steps_per_epoch, args.epochs, args.out,
        samples_a, samples_b, log_every=0)

    after = evaluate(gan, test_masks)
    report = {"untrained": before, "trained": after}
    with open(os.path.join(args.out, "toy_metrics.json"), "w") as f:
        json.dump(report, f, indent=2)
    for stage, metrics in report.items():
        print(f"\n{stage}:")
        for k, v in metrics.items():
            print(f"  {k:32s} {v:.4f}")


if __name__ == "__main__":
    main()
