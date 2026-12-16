"""Streams images from a folder with tf.data.

The 2019 preprocess.py loaded every image into one .npz in RAM, which meant
training only fit on a 20 GB machine. This reads from disk per batch.
"""
import os

import tensorflow as tf

EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp")


def list_images(folder):
    files = sorted(
        os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(EXTENSIONS)
    )
    if not files:
        raise FileNotFoundError(f"no images found in {folder}")
    return files


def _load(path, size, augment):
    img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    img = tf.image.convert_image_dtype(img, tf.float32)  # [0, 1]
    if augment:
        # the paper's jitter: resize ~12% larger, random-crop back, random mirror
        load = int(round(size * 1.12))
        img = tf.image.resize(img, (load, load), method="bicubic", antialias=True)
        img = tf.image.random_crop(img, (size, size, 3))
        img = tf.image.random_flip_left_right(img)
    else:
        img = tf.image.resize(img, (size, size), method="bicubic", antialias=True)
    img = tf.clip_by_value(img, 0.0, 1.0)
    return img * 2.0 - 1.0  # [-1, 1], matching the generator's tanh


def folder_dataset(folder, size, batch_size=1, augment=True, shuffle=True, repeat=False):
    """Returns (dataset, number_of_images)."""
    files = list_images(folder)
    ds = tf.data.Dataset.from_tensor_slices(files)
    if shuffle:
        ds = ds.shuffle(len(files), reshuffle_each_iteration=True)
    if repeat:
        ds = ds.repeat()
    ds = ds.map(lambda p: _load(p, size, augment), num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size, drop_remainder=repeat).prefetch(tf.data.AUTOTUNE)
    return ds, len(files)
