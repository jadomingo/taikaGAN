import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

from cyclegan import CycleGAN, ImagePool, LinearDecay
from data import folder_dataset
from models import make_discriminator, make_generator

SIZE = 32


def tiny_gan():
    return CycleGAN(
        size=SIZE, ngf=8, ndf=8, n_res=1, steps_per_epoch=10, epochs=2, pool_size=4
    )


def random_batch(n=2):
    return tf.random.uniform((n, SIZE, SIZE, 3), -1.0, 1.0, seed=0)


def snapshot(model):
    return [v.numpy().copy() for v in model.trainable_variables]


def changed(before, model):
    return [not np.allclose(b, v.numpy()) for b, v in zip(before, model.trainable_variables)]


# --- the 2019 bug: one generator never trained --------------------------------

def test_generator_step_updates_both_generators_and_no_discriminator():
    gan = tiny_gan()
    a, b = random_batch(), random_batch()
    before = {name: snapshot(m) for name, m in gan.networks().items()}

    gan.generator_step(a, b)

    assert all(changed(before["G_AB"], gan.G_AB)), "G_AB (male->female) did not train"
    assert all(changed(before["G_BA"], gan.G_BA)), "G_BA (female->male) did not train"
    assert not any(changed(before["D_A"], gan.D_A))
    assert not any(changed(before["D_B"], gan.D_B))


def test_discriminator_step_updates_both_discriminators_and_no_generator():
    gan = tiny_gan()
    a, b = random_batch(), random_batch()
    fake_a, fake_b = gan.G_BA(b), gan.G_AB(a)
    before = {name: snapshot(m) for name, m in gan.networks().items()}

    gan.discriminator_step(a, b, fake_a, fake_b)

    assert all(changed(before["D_A"], gan.D_A))
    assert all(changed(before["D_B"], gan.D_B))
    assert not any(changed(before["G_AB"], gan.G_AB))
    assert not any(changed(before["G_BA"], gan.G_BA))


def test_train_step_reports_finite_losses():
    gan = tiny_gan()
    losses = gan.train_step(random_batch(), random_batch())
    assert set(losses) >= {"G_total", "G_adv_AB", "G_adv_BA", "cycle", "identity", "D_A", "D_B"}
    assert all(np.isfinite(v) for v in losses.values())


# --- models -------------------------------------------------------------------

def test_generator_preserves_shape_and_outputs_tanh_range():
    g = make_generator(SIZE, ngf=8, n_res=1)
    x = random_batch(3)
    y = g(x).numpy()
    assert y.shape == x.shape
    assert y.min() >= -1.0 and y.max() <= 1.0


def test_generator_is_per_image_independent_of_batch():
    """Instance norm, not batch norm: an image's output must not depend on its batch-mates."""
    g = make_generator(SIZE, ngf=8, n_res=1)
    x = random_batch(4)
    alone = g(x[:1], training=True).numpy()
    in_batch = g(x, training=True).numpy()[:1]
    np.testing.assert_allclose(alone, in_batch, atol=1e-5)


def test_training_and_inference_modes_agree():
    """The 2019 code produced D's fakes with predict() (BN inference stats) while training
    the generator in training mode. With instance norm both modes are the same function."""
    g = make_generator(SIZE, ngf=8, n_res=1)
    x = random_batch(2)
    np.testing.assert_allclose(g(x, training=True).numpy(), g(x, training=False).numpy(), atol=1e-5)


def test_discriminator_outputs_a_patch_map():
    d = make_discriminator(SIZE, ndf=8)
    out = d(random_batch(2))
    assert out.shape[0] == 2 and out.shape[-1] == 1 and out.shape[1] > 1


# --- helpers ------------------------------------------------------------------

def test_image_pool_returns_history_after_filling():
    pool = ImagePool(size=2, seed=0)
    first = pool.query(np.zeros((2, 4, 4, 3), np.float32))
    np.testing.assert_array_equal(first, 0)  # filling: passes images straight through
    outs = [pool.query(np.ones((1, 4, 4, 3), np.float32)) for _ in range(50)]
    # once full, roughly half the time an older image (zeros) comes back
    assert any(o.max() == 0 for o in outs) and any(o.min() == 1 for o in outs)


def test_image_pool_of_size_zero_is_passthrough():
    pool = ImagePool(size=0)
    x = np.random.rand(2, 4, 4, 3).astype(np.float32)
    np.testing.assert_array_equal(pool.query(x), x)


def test_lr_constant_then_linear_decay_to_zero():
    sched = LinearDecay(2e-4, total_steps=100, decay_start=50)
    assert float(sched(0)) == pytest.approx(2e-4)
    assert float(sched(50)) == pytest.approx(2e-4)
    assert float(sched(75)) == pytest.approx(1e-4)
    assert float(sched(100)) == pytest.approx(0.0)


def test_folder_dataset_scales_to_minus_one_one(tmp_path):
    for i in range(3):
        arr = np.full((40, 50, 3), 255 if i == 0 else 0, np.uint8)
        Image.fromarray(arr).save(tmp_path / f"{i}.png")
    ds, n = folder_dataset(str(tmp_path), size=SIZE, batch_size=3, augment=True)
    assert n == 3
    batch = next(iter(ds)).numpy()
    assert batch.shape == (3, SIZE, SIZE, 3)
    assert batch.min() >= -1.0 and batch.max() <= 1.0
    assert batch.max() == pytest.approx(1.0) and batch.min() == pytest.approx(-1.0)


def test_checkpoint_roundtrip_restores_generators(tmp_path):
    gan = tiny_gan()
    gan.train_step(random_batch(), random_batch())
    x = random_batch(1)
    expected = gan.G_AB(x).numpy()
    gan.export_generators(str(tmp_path))

    g = make_generator(SIZE, ngf=8, n_res=1)
    g.load_weights(str(tmp_path / "G_AB.weights.h5"))
    np.testing.assert_allclose(g(x).numpy(), expected, atol=1e-5)
