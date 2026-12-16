# TaikaGAN v2

A working rewrite of the 2019 TaikaGAN (male ↔ female anime-face translation with
CycleGAN). The original files in the repository root are left as they were. The
scraper (`scrape.py`) and face cropper (`detect.py`) still work for building the
dataset; everything after that lives here.

## Why the 2019 version didn't converge

1. **Half the CycleGAN never trained.** Keras records which weights are trainable
   when a model is compiled. `test.py` recompiled both composite models
   (`# second compile to fix a weird error`) after the `trainable` flags had been
   flipped for the other composite. In that state `G_AB` (male→female) was frozen
   in both composites and never received a gradient. Meanwhile `G_BA` was being
   trained to rebuild male faces from the output of a random network. This is why
   the m2f weights "couldn't be saved" and the cycle couldn't be completed.
2. **Barely any training.** The checkpoints were at epoch 1 and epoch 3, about
   3,800 steps at batch size 1. The paper trains for 200 epochs.
3. **BatchNorm where the paper uses InstanceNorm.** The `keras_contrib` import was
   commented out. With batch size 1, BatchNorm acts like instance norm during
   training. But the fakes shown to the discriminator came from `predict()`, which
   runs BatchNorm in inference mode with running statistics, so D saw a different
   network from the one being optimised.
4. **Checkerboard artifacts** from stride-2 `Conv2DTranspose`.
5. **The whole dataset was held in RAM** as one `.npz`, so training only fit on a
   20 GB machine.

## What changed

| | 2019 | v2 |
|---|---|---|
| Updates | Keras composite models + `trainable` flags | explicit `GradientTape` steps over named variables |
| Normalisation | BatchNorm | InstanceNorm (same in train and inference) |
| Upsampling | `Conv2DTranspose` | nearest resize + conv |
| Data | everything in one `.npz` in RAM | streamed from folders with `tf.data` |
| Augmentation | none | resize +12%, random crop, horizontal flip |
| LR schedule | constant | constant, then linear decay to 0 over the last half |
| Samples | shown "reconstruction" was just the translation again | real A→B→A and B→A→B every epoch |
| Resolution | 256 | 128 by default (`--size 256` works) |

The tests in `tests/` check that the old bug can't come back. One generator step
must change every weight of both generators and none of the discriminators; one
discriminator step must do the reverse. Freezing `G_AB` the way the 2019 code did
makes that test fail.

## Usage

```bash
pip install -r requirements.txt

# 1. dataset: two folders of face crops (see ../scrape.py and ../detect.py)
#    data/male/*.png   data/female/*.png

# 2. train (A = male, B = female)
python train.py --data-a data/male --data-b data/female --out runs/taikagan
python train.py ... --resume            # continue after an interruption

# 3. translate
python translate.py --weights runs/taikagan/G_AB.weights.h5 --input some_faces/ --output swapped/ --side-by-side
```

`runs/taikagan/` contains `losses.csv`, `samples/epoch_NNN.png` (rows: A, A→B,
A→B→A, B, B→A, B→A→B), rolling checkpoints, and both exported generators.

The defaults follow the paper: λ_cycle = 10, identity loss 0.5·λ_cycle, LSGAN
losses, Adam(2e-4, β₁ = 0.5), a 50-image history pool, and batch size 1. With
about 1,250 images per side, 200 epochs at 128px is around 250k generator steps.
That needs a GPU. The sample grids in `samples/` show whether a run is on track
long before it finishes.

## Checking that it converges

The anime dataset isn't included, so `toy_mnist.py` runs a small unpaired task
with a known answer. Domain A is red digits on black and domain B is navy digits
on cream, built from disjoint halves of MNIST. Each test digit's true translation
is known, so the script reports error against ground truth and against two
baselines: doing nothing, and outputting the average B image. The second baseline
is the blurry-average failure the 2019 model fell into.

```bash
python toy_mnist.py --out runs/toy     # ~10 minutes on a laptop CPU
pytest                                 # ~30 s
```

Result of the run above (8 epochs × 250 steps, batch 8, CPU, ~6 minutes). Errors
are mean absolute error in [0, 1] pixel units on all 10,000 MNIST test digits:

| | all pixels | stroke pixels |
|---|---|---|
| A→B, trained | **0.016** | **0.071** |
| B→A, trained | **0.011** | **0.047** |
| baseline: output the mean B image | 0.076 | 0.357 |
| baseline: do nothing | 0.758 | — |

Discriminator losses settle around 0.24, close to the LSGAN equilibrium of 0.25.
In the 2019 run, D won outright.

![toy samples](docs/toy_samples.png)

Rows: A, A→B, A→B→A, B, B→A, B→A→B.
