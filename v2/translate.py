"""Run a trained generator over a folder of images.

    python translate.py --weights runs/taikagan/G_AB.weights.h5 --input faces/ --output swapped/

G_AB maps A->B (male->female), G_BA maps B->A. --size/--ngf/--n-res must match training.
"""
import argparse
import os

import numpy as np
from PIL import Image

from data import folder_dataset, list_images
from models import make_generator
from train import to_uint8


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--ngf", type=int, default=64)
    p.add_argument("--n-res", type=int, default=None)
    p.add_argument("--side-by-side", action="store_true", help="write input and output next to each other")
    args = p.parse_args()

    g = make_generator(args.size, args.ngf, args.n_res)
    g.load_weights(args.weights)
    os.makedirs(args.output, exist_ok=True)

    names = [os.path.basename(f) for f in list_images(args.input)]
    ds, _ = folder_dataset(args.input, args.size, batch_size=8, augment=False, shuffle=False)
    i = 0
    for batch in ds:
        out = to_uint8(g(batch, training=False))
        src = to_uint8(batch)
        for s, o in zip(src, out):
            img = Image.fromarray(np.concatenate([s, o], axis=1) if args.side_by_side else o)
            img.save(os.path.join(args.output, os.path.splitext(names[i])[0] + ".png"))
            i += 1
    print(f"wrote {i} images to {args.output}")


if __name__ == "__main__":
    main()
