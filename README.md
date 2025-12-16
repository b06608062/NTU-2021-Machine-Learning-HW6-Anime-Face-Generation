# Anime Face Generation

## Overview

The goal of this project is to generate high-quality **64×64 anime face images** and evaluate various generative models in terms of both visual quality and quantitative scores.

The following methods are implemented:

- **DCGAN**
- **WGAN**
- **WGANGP**
- **SNGAN**
- **UNET-STYLEGAN2**
- **DDPM (Denoising Diffusion Probabilistic Model)**

**Evaluation Metrics:**

- **FID (Fréchet Inception Distance)** – lower is better ↓
- **AFD (Anime Face Detector score)** – higher is better ↑

**Dataset**
📦 [crypko_data.zip](https://drive.google.com/file/d/1--u1SvLWLg2JDzUoFvcLfndPqdEv1Crg/view?usp=share_link)

---

## Methods

### DCGAN

A classic Generative Adversarial Network that uses convolutional layers in both the generator and discriminator. It is trained with binary cross-entropy loss to generate visually plausible images.

### WGAN

Improves training stability by replacing the BCE loss with the **Wasserstein distance**, providing smoother gradients and alleviating mode collapse.

### WGANGP

An enhanced version of WGAN with **Gradient Penalty** instead of weight clipping, further stabilizing training and improving image quality.

### SNGAN

Applies **Spectral Normalization** to the discriminator to enforce the Lipschitz constraint.
This results in more stable training and sharper generated images.

### UNET-STYLEGAN2

A hybrid model combining **StyleGAN2’s modulated convolution generator** with a **U-Net-based discriminator**:

- **Style modulation** controls per-layer visual features and enhances diversity.
- The **U-Net discriminator** captures both global face structure and local texture consistency.
- Integrates training techniques such as **DiffAug**, **CutMix**, **TTUR**, and **EMA** to improve stability and visual quality.

This model achieves the **best overall performance** among all GAN-based methods in this homework (2021).

### DDPM

A **Diffusion Model** that generates images by progressively denoising Gaussian noise.

---

## Results

### 🌀 UNET-STYLEGAN2

- **AFD:** 0.905
- **FID:** 7,830.12
- **Leaderboard Rank:** 8 / 1,000+

![This is an image](./result.jpg)
![This is an image](./result/UNET-STYLEGAN2.jpg)

---

### 🌫️ DDPM

![This is an image](./result/DDPM.png)

---

## How to Reproduce

1. **Clone the repository**

   ```bash
   git clone https://github.com/b06608062/NTU-2021-Machine-Learning-HW6-Anime-Face-Generation.git
   cd NTU-2021-Machine-Learning-HW6-Anime-Face-Generation
   ```

2. **Download and extract the `crypko_data.zip` to the project root**

   After extraction, the folder structure should look like:

   ```
   faces/
     ├─ 0.jpg
     ├─ 1.jpg
     ├─ 2.jpg
     └─ ...
   ```

---

### 🌀 UNET-STYLEGAN2

3. **Create and activate the virtual environment**

   ```bash
   conda create -n usg2 python=3.9 -y
   conda activate usg2
   python -m pip install --upgrade pip
   ```

4. **Install dependencies**

   ```bash
   # https://pytorch.org
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install numpy pillow tqdm fire retry linear-attention-transformer einops
   ```

5. **Train the model**

   ```bash
   python UNET-STYLEGAN2.py
   ```

---

### 🌫️ DDPM

6. **Create and activate the virtual environment**

   ```bash
   conda create -n ddpm python=3.10 -y
   conda activate ddpm
   python -m pip install --upgrade pip
   ```

7. **Install dependencies**

   ```bash
   # https://pytorch.org
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
   pip install denoising-diffusion-pytorch
   ```

8. **Train the model**

   ```bash
   python DDPM.py
   ```

---

## References

- [Radford et al., _DCGAN_ (2016)](https://arxiv.org/abs/1511.06434)
- [Arjovsky et al., _WGAN_ (2017)](https://arxiv.org/abs/1701.07875)
- [Gulrajani et al., _WGAN-GP_ (2017)](https://arxiv.org/abs/1704.00028)
- [Miyato et al., _SNGAN_ (2018)](https://arxiv.org/abs/1802.05957)
- [Karras et al., _StyleGAN2_ (2020)](https://arxiv.org/abs/1912.04958)
- [Lucidrains — _unet-stylegan2_](https://github.com/lucidrains/unet-stylegan2)
- [Ho et al., _DDPM_ (2020)](https://arxiv.org/abs/2006.11239)
- [Lucidrains — _denoising-diffusion-pytorch_](https://github.com/lucidrains/denoising-diffusion-pytorch)
