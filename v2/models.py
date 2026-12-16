"""CycleGAN networks (Zhu et al. 2017, https://arxiv.org/abs/1703.10593).

Changes from the 2019 models.py, each aimed at something that went wrong then:
  * InstanceNormalization instead of BatchNormalization. With batch size 1 and
    predict()-generated fakes, BatchNorm made the network behave differently in
    training and inference; instance norm is the same function in both modes.
  * Upsampling is nearest-neighbour resize + conv instead of Conv2DTranspose,
    which removes the checkerboard pattern visible in the 2019 outputs
    (Odena et al. 2016, https://distill.pub/2016/deconv-checkerboard/).
  * Weights initialised from N(0, 0.02), as in the paper.
"""
import keras
import tensorflow as tf
from keras import layers

INIT = keras.initializers.RandomNormal(0.0, 0.02)


@keras.saving.register_keras_serializable("taikagan")
class InstanceNormalization(layers.Layer):
    """Normalises each image and channel over its own spatial dimensions."""

    def __init__(self, epsilon=1e-5, **kwargs):
        super().__init__(**kwargs)
        self.epsilon = epsilon

    def build(self, input_shape):
        ch = input_shape[-1]
        self.gamma = self.add_weight(
            name="gamma", shape=(ch,), initializer=keras.initializers.RandomNormal(1.0, 0.02)
        )
        self.beta = self.add_weight(name="beta", shape=(ch,), initializer="zeros")

    def call(self, x):
        mean, var = tf.nn.moments(x, axes=[1, 2], keepdims=True)
        return self.gamma * (x - mean) * tf.math.rsqrt(var + self.epsilon) + self.beta

    def get_config(self):
        return {**super().get_config(), "epsilon": self.epsilon}


@keras.saving.register_keras_serializable("taikagan")
class ReflectionPad2D(layers.Layer):
    def __init__(self, pad, **kwargs):
        super().__init__(**kwargs)
        self.pad = pad

    def call(self, x):
        p = self.pad
        return tf.pad(x, [[0, 0], [p, p], [p, p], [0, 0]], mode="REFLECT")

    def get_config(self):
        return {**super().get_config(), "pad": self.pad}


def _conv(x, filters, kernel, stride=1, reflect=0):
    if reflect:
        x = ReflectionPad2D(reflect)(x)
    padding = "valid" if reflect else "same"
    return layers.Conv2D(filters, kernel, stride, padding=padding, kernel_initializer=INIT)(x)


def _resnet_block(x, filters):
    y = _conv(x, filters, 3, reflect=1)
    y = InstanceNormalization()(y)
    y = layers.ReLU()(y)
    y = _conv(y, filters, 3, reflect=1)
    y = InstanceNormalization()(y)
    return layers.Add()([x, y])


def default_res_blocks(size):
    """The paper uses 6 residual blocks at 128px and 9 at 256px and above."""
    return 6 if size <= 128 else 9


def make_generator(size, ngf=64, n_res=None, name="generator"):
    """c7s1-64, d128, d256, R256 x n_res, u128, u64, c7s1-3 (ngf scales every width)."""
    n_res = default_res_blocks(size) if n_res is None else n_res
    inp = layers.Input((size, size, 3))

    x = _conv(inp, ngf, 7, reflect=3)
    x = InstanceNormalization()(x)
    x = layers.ReLU()(x)
    for mult in (2, 4):
        x = _conv(x, ngf * mult, 3, stride=2)
        x = InstanceNormalization()(x)
        x = layers.ReLU()(x)

    for _ in range(n_res):
        x = _resnet_block(x, ngf * 4)

    for mult in (2, 1):
        x = layers.UpSampling2D(2, interpolation="nearest")(x)
        x = _conv(x, ngf * mult, 3, reflect=1)
        x = InstanceNormalization()(x)
        x = layers.ReLU()(x)

    x = _conv(x, 3, 7, reflect=3)
    out = layers.Activation("tanh")(x)
    return keras.Model(inp, out, name=name)


def make_discriminator(size, ndf=64, name="discriminator"):
    """70x70 PatchGAN: C64-C128-C256-C512, then a 1-channel conv. No norm on the first layer."""
    inp = layers.Input((size, size, 3))
    x = layers.Conv2D(ndf, 4, 2, padding="same", kernel_initializer=INIT)(inp)
    x = layers.LeakyReLU(0.2)(x)
    for mult, stride in ((2, 2), (4, 2), (8, 1)):
        x = layers.Conv2D(ndf * mult, 4, stride, padding="same", kernel_initializer=INIT)(x)
        x = InstanceNormalization()(x)
        x = layers.LeakyReLU(0.2)(x)
    out = layers.Conv2D(1, 4, 1, padding="same", kernel_initializer=INIT)(x)
    return keras.Model(inp, out, name=name)
