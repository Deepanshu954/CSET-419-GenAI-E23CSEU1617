# Generative AI Labs

Four small labs from a university course on generative AI, written in Python with PyTorch.

| Clothes invented by a GAN (week 2) | Digits invented by a VAE (week 3) |
| :--: | :--: |
| ![25 generated pictures of shoes, shirts and trousers](docs/gan.png) | ![64 generated handwritten digits, slightly blurred](docs/vae.png) |

| Week | Topic | Result |
| --- | --- | --- |
| [1](Week1) | Images with Stable Diffusion, used to train a DenseNet classifier | Did not work: 0% on the test images. 20 generated X-ray pictures for 10 classes are far too few. |
| [2](Week2) | A GAN trained on Fashion-MNIST | Clothes can be recognised after 50 epochs, with some noise left. |
| [3](Week3) | A variational autoencoder trained on MNIST | Clear but slightly blurred digits, which is typical for this kind of model. |
| [4](Week4) | Text with n-grams, RNN, LSTM, GRU and a Transformer | Five ways to continue a sentence, all trained on one short text and started from one menu. |

## Run a lab

```bash
pip install torch torchvision matplotlib numpy tqdm
cd Week3
python vae_lab.py      # week 2: gan_lab.py, week 4: main.py
```

The scripts download their datasets themselves. Week 1 is a notebook that needs a graphics card, for example on Google Colab.
