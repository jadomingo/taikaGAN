"""CycleGAN training logic.

The 2019 version used the Keras "composite model" pattern: freeze the
discriminator and the other generator via `.trainable = False`, then compile.
Keras captures trainable weights at compile time, and a later "second compile
to fix a weird error" recompiled both composites after the flags had been
flipped for the *other* composite. Net effect: G_AB (male->female) was frozen
in both composites and never received a gradient.

Here every update is an explicit GradientTape step that names exactly which
variables it changes, so there are no trainable flags to get out of sync.
"""
import os

import keras
import numpy as np
import tensorflow as tf

from models import make_discriminator, make_generator


class LinearDecay(keras.optimizers.schedules.LearningRateSchedule):
    """Constant learning rate, then linear decay to zero (the paper's 100 + 100 epochs)."""

    def __init__(self, initial_lr, total_steps, decay_start):
        self.initial_lr = initial_lr
        self.total_steps = total_steps
        self.decay_start = decay_start

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        span = tf.maximum(float(self.total_steps - self.decay_start), 1.0)
        frac = tf.clip_by_value((step - self.decay_start) / span, 0.0, 1.0)
        return self.initial_lr * (1.0 - frac)

    def get_config(self):
        return {
            "initial_lr": self.initial_lr,
            "total_steps": self.total_steps,
            "decay_start": self.decay_start,
        }


class ImagePool:
    """History buffer of generated images (Shrivastava et al. 2017), used to train D.

    Once full, each incoming image is returned as-is with probability 0.5, or
    swapped for a random older image that it then replaces.
    """

    def __init__(self, size=50, seed=None):
        self.size = size
        self.images = []
        self.rng = np.random.default_rng(seed)

    def query(self, batch):
        batch = np.asarray(batch)
        if self.size == 0:
            return batch
        out = []
        for img in batch:
            if len(self.images) < self.size:
                self.images.append(img)
                out.append(img)
            elif self.rng.random() < 0.5:
                idx = self.rng.integers(len(self.images))
                out.append(self.images[idx])
                self.images[idx] = img
            else:
                out.append(img)
        return np.stack(out)


def _mse(x, target):
    return tf.reduce_mean(tf.square(x - target))


def _l1(x, y):
    return tf.reduce_mean(tf.abs(x - y))


class CycleGAN:
    """A = male, B = female in TaikaGAN, but nothing here depends on that."""

    def __init__(
        self,
        size=128,
        ngf=64,
        ndf=64,
        n_res=None,
        lr=2e-4,
        beta_1=0.5,
        lambda_cycle=10.0,
        lambda_identity=0.5,
        pool_size=50,
        steps_per_epoch=1000,
        epochs=200,
        decay_epochs=None,
    ):
        self.size = size
        self.lambda_cycle = lambda_cycle
        # identity weight is relative to the cycle weight, as in the reference implementation
        self.lambda_id = lambda_identity * lambda_cycle

        self.G_AB = make_generator(size, ngf, n_res, name="G_AB")
        self.G_BA = make_generator(size, ngf, n_res, name="G_BA")
        self.D_A = make_discriminator(size, ndf, name="D_A")
        self.D_B = make_discriminator(size, ndf, name="D_B")

        total = steps_per_epoch * epochs
        decay_epochs = epochs // 2 if decay_epochs is None else decay_epochs
        decay_start = steps_per_epoch * (epochs - decay_epochs)
        self.g_opt = keras.optimizers.Adam(LinearDecay(lr, total, decay_start), beta_1=beta_1)
        self.d_opt = keras.optimizers.Adam(LinearDecay(lr, total, decay_start), beta_1=beta_1)

        self.pool_A = ImagePool(pool_size)
        self.pool_B = ImagePool(pool_size)

    def networks(self):
        return {"G_AB": self.G_AB, "G_BA": self.G_BA, "D_A": self.D_A, "D_B": self.D_B}

    @property
    def generator_variables(self):
        return self.G_AB.trainable_variables + self.G_BA.trainable_variables

    @property
    def discriminator_variables(self):
        return self.D_A.trainable_variables + self.D_B.trainable_variables

    @tf.function
    def generator_step(self, real_a, real_b):
        with tf.GradientTape() as tape:
            fake_b = self.G_AB(real_a, training=True)
            fake_a = self.G_BA(real_b, training=True)
            rec_a = self.G_BA(fake_b, training=True)
            rec_b = self.G_AB(fake_a, training=True)

            # least-squares GAN loss: generators want D to output 1 on fakes
            adv_ab = _mse(self.D_B(fake_b, training=True), 1.0)
            adv_ba = _mse(self.D_A(fake_a, training=True), 1.0)
            cycle = _l1(rec_a, real_a) + _l1(rec_b, real_b)
            loss = adv_ab + adv_ba + self.lambda_cycle * cycle

            if self.lambda_id > 0:
                identity = _l1(self.G_AB(real_b, training=True), real_b) + _l1(
                    self.G_BA(real_a, training=True), real_a
                )
                loss += self.lambda_id * identity
            else:
                identity = tf.constant(0.0)

        variables = self.generator_variables
        self.g_opt.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return fake_a, fake_b, {
            "G_total": loss,
            "G_adv_AB": adv_ab,
            "G_adv_BA": adv_ba,
            "cycle": cycle,
            "identity": identity,
        }

    @tf.function
    def discriminator_step(self, real_a, real_b, fake_a, fake_b):
        with tf.GradientTape() as tape:
            d_a = 0.5 * (
                _mse(self.D_A(real_a, training=True), 1.0)
                + _mse(self.D_A(fake_a, training=True), 0.0)
            )
            d_b = 0.5 * (
                _mse(self.D_B(real_b, training=True), 1.0)
                + _mse(self.D_B(fake_b, training=True), 0.0)
            )
            loss = d_a + d_b
        variables = self.discriminator_variables
        self.d_opt.apply_gradients(zip(tape.gradient(loss, variables), variables))
        return {"D_A": d_a, "D_B": d_b}

    def train_step(self, real_a, real_b):
        fake_a, fake_b, g_losses = self.generator_step(real_a, real_b)
        fake_a = self.pool_A.query(fake_a.numpy())
        fake_b = self.pool_B.query(fake_b.numpy())
        d_losses = self.discriminator_step(real_a, real_b, fake_a, fake_b)
        return {k: float(v) for k, v in {**g_losses, **d_losses}.items()}

    def checkpoint(self, **extra):
        return tf.train.Checkpoint(
            G_AB=self.G_AB,
            G_BA=self.G_BA,
            D_A=self.D_A,
            D_B=self.D_B,
            g_opt=self.g_opt,
            d_opt=self.d_opt,
            **extra,
        )

    def export_generators(self, directory):
        os.makedirs(directory, exist_ok=True)
        self.G_AB.save_weights(os.path.join(directory, "G_AB.weights.h5"))
        self.G_BA.save_weights(os.path.join(directory, "G_BA.weights.h5"))
