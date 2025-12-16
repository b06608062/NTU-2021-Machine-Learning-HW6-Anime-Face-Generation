import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

from denoising_diffusion_pytorch import Unet, GaussianDiffusion, Trainer

DATA_ROOT = "./faces"
WORK_ROOT = "./DDPM"
os.makedirs(WORK_ROOT, exist_ok=True)

model = Unet(
    dim=64,
    dim_mults=(1, 2, 4),
    flash_attn=False,
)

diffusion = GaussianDiffusion(
    model,
    image_size=64,
    timesteps=1000,
    sampling_timesteps=150,
)

trainer = Trainer(
    diffusion,
    DATA_ROOT,
    train_batch_size=64,
    train_lr=8e-5,
    train_num_steps=150000,
    gradient_accumulate_every=2,
    ema_decay=0.995,
    amp=True,
    calculate_fid=False,
    results_folder=WORK_ROOT,
    save_and_sample_every=1000,
)


if __name__ == "__main__":
    # trainer.load(150)
    trainer.train()
