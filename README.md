# DeTok: Latent Denoising Makes Good Visual Tokenizers <br><sub>Official PyTorch Implementation</sub>

[![arXiv](https://img.shields.io/badge/arXiv-2507.15856-b31b1b.svg)](https://arxiv.org/abs/2507.15856)&nbsp;
[![huggingface](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-DeTok-yellow)](https://huggingface.co/jjiaweiyang/l-DeTok)&nbsp;

<p align="center">
  <img src="assets/method.png" width="720">
</p>

This is a PyTorch/GPU implementation of the paper **Latent Denoising Makes Good Visual Tokenizers**:

```
@article{yang2025detok,
  title={Latent Denoising Makes Good Visual Tokenizers},
  author={Jiawei Yang and Tianhong Li and Lijie Fan and Yonglong Tian and Yue Wang},
  journal={arXiv preprint arXiv:2507.15856},
  year={2025}
}
```

This repo contains:

* 🪐 A simple PyTorch implementation of [l-DeTok](models/detok.py) tokenizer and various generative models ([MAR](models/mar.py), [RandARDiff](models/ardiff.py), [RasterARDiff](models/ardiff.py), [DiT](models/dit.py), [SiT](models/sit.py), and [LightningDiT](models/lightningdit.py))
* ⚡️ Pre-trained DeTok tokenizers and MAR models trained on ImageNet 256x256
* 🛸 Training and evaluation scripts for tokenizer and generative models
* 🎉 Hugging Face for easy access to pre-trained models

## Preparation


### Installation

Download the code:
```bash
git clone https://github.com/Jiawei-Yang/detok.git
cd detok
```

Create and activate conda environment:
```bash
conda create -n detok python=3.10 -y && conda activate detok
pip install -r requirements.txt
```

### Dataset
Create `data/` folder by `mkdir data/` then download [ImageNet](http://image-net.org/download) dataset. You can either:
1. Download it directly to `data/imagenet/` 
2. Create a symbolic link: `ln -s /path/to/your/imagenet data/imagenet`


### Download Required Files

Create data directory and download required files:
```bash
mkdir data/
# Download everything from huggingface
huggingface-cli download jjiaweiyang/l-DeTok --local-dir released_model
mv released_model/train.txt data/
mv released_model/val.txt data/
mv released_model/fid_stats data/
mv released_model/imagenet-val-prc.zip ./data/

# Unzip: imagenet-val-prc.zip for precision & recall evaluation
python -m zipfile -e ./data/imagenet-val-prc.zip ./data/
```

### Data Organization

Your data directory should be organized as follows:
```
data/
├── fid_stats/          # FID statistics
│   ├── adm_in256_stats.npz
│   └── val_fid_statistics_file.npz
├── imagenet/           # ImageNet dataset (or symlink)
│   ├── train/
│   └── val/
├── imagenet-val-prc/   # Precision-recall data
├── train.txt           # Training file list
└── val.txt             # Validation file list
```

## Models

For convenience, our pre-trained models will be available on Hugging Face:

| Model               | Type      | Params | Hugging Face |
|---------------------|-----------|-------|-------------|
| DeTok-BB            | Tokenizer | 172M  | [🤗 detok-bb](https://huggingface.co/jjiaweiyang/l-DeTok/resolve/main/detok-BB-gamm3.0-m0.7.pth) |
| DeTok-BB-decoder_ft | Tokenizer | 172M  | [🤗 detok-bb-decoder_ft](https://huggingface.co/jjiaweiyang/l-DeTok/resolve/main/detok-BB-gamm3.0-m0.7-decoder_tuned.pth) |
| MAR-Base            | Generator | 208M  | [🤗 mar-base](https://huggingface.co/jjiaweiyang/l-DeTok/resolve/main/mar_base.pth) |
| MAR-Large           | Generator | 479M  | [🤗 mar-large](https://huggingface.co/jjiaweiyang/l-DeTok/resolve/main/mar_large.pth) |

FID-50k with CFG:
|cfg| MAR Model                         | FID-50K | Inception Score |
|---|-----------------------------------|---------|-----------------|
|3.9| MAR-Base + DeTok-BB               | 1.61    | 289.7           |
|3.9| MAR-Base + DeTok-BB-decoder_ft    | 1.55    | 291.0           |
|3.4| MAR-Large + DeTok-BB              | 1.43    | 303.5           |
|3.4| MAR-Large + DeTok-BB-decoder_ft   | 1.32    | 304.1           |

## Usage

### Demo
Run our demo using notebook at [demo.ipynb](demo.ipynb)


## Training

### 1. Tokenizer Training

Train DeTok tokenizer with denoising:
```bash
project=tokenizer_training
exp_name=detokBB-g3.0-m0.7-200ep
batch_size=32  # global batch size = batch_size x num_nodes x 8 = 1024
num_nodes=4    # adjust for your multi-node setup
YOUR_WANDB_ENTITY=""  # change to your wandb entity

torchrun --nproc_per_node=8 --nnodes=$num_nodes --node_rank=${NODE_RANK} --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} \
    main_reconstruction.py \
    --project $project --exp_name $exp_name --auto_resume \
    --batch_size $batch_size --model detok_BB \
    --gamma 3.0 --mask_ratio 0.7 \
    --online_eval \
    --epochs 200 --discriminator_start_epoch 100 \
    --data_path ./data/imagenet/train \
    --entity $YOUR_WANDB_ENTITY --enable_wandb
```

Decoder fine-tuning:
```bash
project=tokenizer_training
exp_name=detokBB-g3.0-m0.7-200ep-decoder_ft-100ep
batch_size=32
num_nodes=4
pretrained_tok=work_dirs/tokenizer_training/detokBB-g3.0-m0.7-200ep/checkpoints/latest.pth
YOUR_WANDB_ENTITY=""

torchrun --nproc_per_node=8 --nnodes=$num_nodes --node_rank=${NODE_RANK} --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} \
    main_reconstruction.py \
    --project $project --exp_name $exp_name --auto_resume \
    --batch_size $batch_size --model detok_BB \
    --load_from $pretrained_tok \
    --online_eval --train_decoder_only \
    --perceptual_weight 0.1 \
    --gamma 0.0 --mask_ratio 0.0 \
    --blr 5e-5 --warmup_rate 0.05 \
    --epochs 100 --discriminator_start_epoch 0 \
    --data_path ./data/imagenet/train \
    --entity $YOUR_WANDB_ENTITY --enable_wandb
```
# initial recon 0.0243  perceptual_loss: 0.3082

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_debug --use_znorm --batch_size 128 --model FlowTok_SS --token_channels 64 --mask_ratio 0.6 --noise_ratio 0.3 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 1. --diff_leak 0.0001 --warmup_rate 0.02 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 > flowtok.debug.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_denoise --use_znorm --batch_size 128 --model FlowTok_SS --token_channels 32 --extra_tokens 16 --mask_ratio 0.6 --noise_ratio 0.3 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 1. --diff_leak 0.001 --denoise_weight 1. --denoise_leak 0.001 --warmup_rate 0.02 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 > flowtok.denoise.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_denoise_wide --use_znorm --batch_size 224 --model FlowTok_SS --token_channels 128 --extra_tokens 16 --mask_ratio 0.7 --noise_ratio 1.0 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 1. --diff_leak 0.001 --denoise_weight 1. --denoise_leak 0.001 --warmup_rate 0.02 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 > flowtok.denoise_wide.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_denoise --use_znorm --batch_size 224 --model FlowTok_SS --token_channels 64 --extra_tokens 16 --mask_ratio 0.6 --noise_ratio 0.3 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 0.1 --diff_leak 0.0001 --denoise_weight 0.2 --denoise_leak 0.001 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 > flowtok.denoise.new.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_denoise_wide --use_znorm --batch_size 224 --model FlowTok_SS --token_channels 128 --extra_tokens 16 --mask_ratio 0.6 --noise_ratio 0.3 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 64 --diff_weight 0.1 --diff_leak 0.0001 --denoise_weight 0.1 --denoise_leak 0.0001 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 1.0 --allwd > flowtok.denoise.new.wide.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_denoise_small --use_znorm --batch_size 224 --model FlowTok_SS --token_channels 32 --extra_tokens 16 --mask_ratio 0.6 --noise_ratio 0.3 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 64 --diff_weight 0.1 --diff_leak 0.0001 --denoise_weight 0.1 --denoise_leak 0.0001 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 1.0 --allwd --cov_weight 1. > flowtok.denoise.new.small.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_denoise_small_byol --use_znorm --batch_size 224 --model FlowTok_SS --token_channels 32 --extra_tokens 16 --mask_ratio 0.6 --noise_ratio 0.3 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 64 --diff_weight 0.1 --diff_leak 0.000 --denoise_weight 0.1 --denoise_leak 0.0001 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 1.0 --allwd --cov_weight 1. --byol_weight 10 --diffbyol_weight 1 > flowtok.denoise.new.smallbyol.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_byol --use_znorm --batch_size 224 --model FlowTok_SS --token_channels 32 --extra_tokens 1 --mask_ratio 0.7 --noise_ratio 0.4 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 0.01 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 1.0 --allwd --cov_weight 0. --byol_weight 1 --diffbyol_weight 1 > flowtok.byol.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_byol_new --use_znorm --batch_size 192 --model FlowTok_SS --token_channels 32 --extra_tokens 1 --mask_ratio 0.7 --noise_ratio 0.1 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 0.1 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 1.0 --allwd --cov_weight 0. --byol_weight 1. --diffbyol_weight 1. --diff_img_ratio 0.125 > flowtok.byol.new.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_repa --use_znorm --batch_size 160 --model FlowTok_SS --token_channels 24 --extra_tokens 1 --mask_ratio 0.7 --noise_ratio 0.1 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 0.1 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 1.0 --cov_weight 0. --byol_weight 1. --diffbyol_weight 1. --diff_img_ratio 0.0626 --align_weight 0.03 --m_align 0.0 > flowtok.repa.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_repanew --use_znorm --batch_size 160 --model FlowTok_SpSp --token_channels 32 --extra_tokens 1 --mask_ratio 0.7 --noise_ratio 0.1 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 0.1 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 1.0 --cov_weight 0. --byol_weight 1. --diffbyol_weight 1. --diff_img_ratio 0.0626 --align_weight 1.0 --m_align 0.05 --dino_path dinov3-vits16plus-pretrain-lvd1689m --ema_rate 0.99 --align_layers 6 > flowtok.repanew.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_repanew_withhead --use_znorm --batch_size 192 --model FlowTok_SS --token_channels 32 --extra_tokens 1 --mask_ratio 0.7 --noise_ratio 0.1 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 0.1 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --cov_weight 0. --byol_weight 1. --diffbyol_weight 1. --diff_img_ratio 0.0626 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --m_align 0.00 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd >> flowtok.repanew_withhead.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_repanew_withhead_continue --use_znorm --batch_size 192 --model FlowTok_SS --token_channels 32 --extra_tokens 1 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 0.1 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --cov_weight 0. --byol_weight 1. --diffbyol_weight 1. --diff_img_ratio 0.0626 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --m_align 0.00 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd --load_from work_dirs/flowtok/flowtok_repanew_withhead/checkpoints/epoch_0045.pth > flowtok.repanew_withhead.continue.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_repa_crop --use_znorm --batch_size 192 --model FlowTok_SS --token_channels 16 --extra_tokens 1 --mask_ratio 0.7 --noise_ratio 0.3 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 64 --cos_weight 4 --diff_weight 0.1 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --cov_weight 0. --byol_weight 1. --diffbyol_weight 1. --diff_img_ratio 0.0626 --align1_weight 1 --align2_weight 1 --align3_weight 1 --m_align 0.00 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd > flowtok.repa_crop.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_repa_crop2 --use_znorm --batch_size 192 --model FlowTok_SS --token_channels 32 --extra_tokens 1 --mask_ratio 0.7 --noise_ratio 0.0 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1 --diff_weight 0.1 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --cov_weight 0. --byol_weight 1. --diffbyol_weight 1. --diff_img_ratio 0.0626 --align1_weight 10. --align2_weight 1 --align3_weight 1 --m_align 0.00 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd > flowtok.repa_crop2.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_repa_crop3 --use_znorm --batch_size 192 --model FlowTok_SS --token_channels 32 --extra_tokens 1 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1 --diff_weight 0.1 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --cov_weight 0. --byol_weight 1. --diffbyol_weight 1. --diff_img_ratio 0.0626 --align1_weight 1. --align2_weight 1 --align3_weight 1 --m_align 0.00 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd > flowtok.repa_crop3.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project flowtok --exp_name flowtok_repa_crop3_share --use_znorm --batch_size 192 --model FlowTok_SS --token_channels 32 --extra_tokens 1 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1 --diff_weight 0.1 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --cov_weight 0. --byol_weight 1. --diffbyol_weight 1. --diff_img_ratio 0.0626 --align1_weight 1. --align2_weight 1 --align3_weight 1 --m_align 0.00 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd > flowtok.repa_crop3_share.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug --use_znorm --batch_size 192 --model FlowTok_MM --token_channels 16 --extra_tokens 1 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 100 --discriminator_start_epoch 50 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1 --diff_weight 1.0 --diff_leak 1.0  --byol_weight 1. --align1_weight 1. --align2_weight 1 --align3_weight 1  > uniflowtok.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug2 --use_znorm --batch_size 512 --model FlowTok_MM --token_channels 16 --extra_tokens 1 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1 --diff_weight 1.0 --diff_leak 1.0  --byol_weight 1. --align1_weight 1. --align2_weight 1 --align3_weight 1 --perceptual_loss convnext_s >> uniflowtok2.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug3 --use_znorm --batch_size 512 --model FlowTok_MM --token_channels 16 --extra_tokens 1 --mask_ratio 0.3 --noise_ratio 0.00 --epochs 100 --discriminator_start_epoch 50 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1 --diff_weight 1.0 --diff_leak 1.0  --byol_weight 1. --align1_weight 1. --align2_weight 1 --align3_weight 1 --log_weight 1 --perceptual_loss convnext_s --resume_from  work_dirs/uniflowtok/debug2/checkpoints/epoch_0020.pth > uniflowtok3.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug4 --use_znorm --batch_size 512 --model FlowTok_MM --token_channels 16 --extra_tokens 1 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 100 --discriminator_start_epoch 50 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1 --diff_weight 1.0 --diff_leak 1.0  --byol_weight 1. --align1_weight 1. --align2_weight 1 --align3_weight 1 --log_weight 1 --perceptual_loss convnext_s --resume_from  work_dirs/uniflowtok/debug2/checkpoints/epoch_0020.pth > uniflowtok4.out & #no pathaug


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug5 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 1 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 4 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1 --diff_weight 1.0 --diff_leak 1.0  --byol_weight 0.1 --align1_weight 1. --align2_weight 1 --align3_weight 1 --nonoise_weight 4 --perceptual_loss convnext_s --weight_decay 1e-2 --separate_forward > uniflowtok5.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug6 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 1 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 6 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 12 --cos_weight 1 --diff_weight 1.0 --diff_leak 1.0  --byol_weight 5.0 --align1_weight 1. --align2_weight 1 --align3_weight 1 --perceptual_loss convnext_s --weight_decay 1e-2 > uniflowtok6.out & !!!


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug7 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 1 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 6 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 12 --cos_weight 1 --diff_weight 1.0 --diff_leak 1.0  --byol_weight 0.1 --align1_weight 1. --align2_weight 1 --align3_weight 1 --perceptual_loss convnext_s --weight_decay 1e-2 --resume_from  work_dirs/uniflowtok/debug6/checkpoints/epoch_0039.pth > uniflowtok7.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug8 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 1 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --ema_rate 0.99 --align_layers 6 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 2. --reconstruction_weight 32 --cos_weight 1 --diff_weight 1.0 --diff_leak 1.0  --byol_weight 5.0 --align1_weight 1. --align2_weight 1 --align3_weight 1 --perceptual_loss convnext_s --weight_decay 1e-2 --load_from  work_dirs/uniflowtok/debug6/checkpoints/epoch_0039.pth > uniflowtok8.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug9 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 64 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 5.0 --align1_weight 1. --align2_weight 1 --align3_weight 1 --perceptual_loss convnext_s --weight_decay 1e-2 --ema_rate 0.99 > uniflowtok9.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug9 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 64 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --allwd --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 5.0 --align1_weight 1. --align2_weight 1 --align3_weight 1 --perceptual_loss convnext_s --weight_decay 1e-2 --ema_rate 0.99 > uniflowtok9.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug10 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 64 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 4. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 5.0 --align1_weight 0. --align2_weight 1. --align3_weight 1. --perceptual_loss convnext_s --weight_decay 1e-4 --ema_rate 0.99 --load_from  work_dirs/uniflowtok/debug9/checkpoints/epoch_0059.pth --train_decoder_only > uniflowtok10.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug11 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 4 --extra_tokens 16 --mask_ratio 0.0 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 1 --allwd --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 64 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --byol_weight 1.0 --align1_weight 10. --align2_weight 10. --align3_weight 10. --perceptual_loss convnext_s --weight_decay 1e-2 --ema_rate 0.99  > uniflowtok11.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug12 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 4 --extra_tokens 16 --mask_ratio 0.0 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --allwd --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --byol_weight 1.0 --align1_weight 10. --align2_weight 10. --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --ema_rate 0.99  > uniflowtok12.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug13 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 16 --mask_ratio 0.0 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --allwd --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --byol_weight 1.0 --align1_weight 10. --align2_weight 10. --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --ema_rate 0.99  > uniflowtok13.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug14 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 16 --mask_ratio 0.0 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --allwd --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 1.0 --align1_weight 10. --align2_weight 10. --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --ema_rate 0.99  > uniflowtok14.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug15 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 16 --mask_ratio 0.0 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --allwd --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 1.0 --align1_weight 10. --align2_weight 10. --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --ema_rate 0.99 --load_from work_dirs/uniflowtok/debug14/checkpoints/epoch_0007.pth > uniflowtok15.out & # with 1, 3 pathaug


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug16 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 16 --mask_ratio 0.0 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --allwd --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 1.0 --align1_weight 10. --align2_weight 10. --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --ema_rate 0.99 > uniflowtok16.out & # with 1,3 sigmoid noise and mask pathaug

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug17 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 16 --mask_ratio 0.0 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --allwd --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 1.0 --align1_weight 10. --align2_weight 10. --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --ema_rate 0.99 > uniflowtok17.out & # with uniform noise and mask pathaug

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug18 --use_znorm --batch_size 256 --model FlowTok_MM --token_channels 16 --extra_tokens 16 --mask_ratio 0.0 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 5 --align_startlayer 0 --head_layer 1 --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 1.0 --align1_weight 10. --align2_weight 10. --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --ema_rate 0.99 >> uniflowtok18.out & # with (1, 3) noise and uniform mask pathaug, dit block for flow

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug19 --use_znorm --batch_size 192 --model FlowTok_MM --token_channels 16 --extra_tokens 16 --mask_ratio 0.7 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 8 --align_startlayer 0 --head_layer 0 --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 25.0 --align1_weight 3. --align2_weight 3. --align3_weight 3. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --ema_rate 0.99 >> uniflowtok19.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug21 --use_znorm --batch_size 192 --model FlowTok_MM --token_channels 16 --extra_tokens 16 --mask_ratio 0.6 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 8 --align_startlayer 0 --head_layer 0 --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 40.0 --align1_weight 1. --align2_weight 1. --align3_weight 1. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 >> uniflowtok21.out & #no mask and noise


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug22 --use_znorm --batch_size 224 --model FlowTok_MM --token_channels 32 --extra_tokens 64 --mask_ratio 0.65 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 8 --align_startlayer 0 --head_layer 0 --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 25.0 --align1_weight 3. --align2_weight 3. --align3_weight 3. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.99 > uniflowtok22.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project uniflowtok --exp_name debug23 --use_znorm --batch_size 224 --model FlowTok_MM --token_channels 32 --extra_tokens 64 --mask_ratio 0.65 --noise_ratio 0.05 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 8 --align_startlayer 0 --head_layer 0 --warmup_rate 0.005 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 25.0 --align1_weight 3. --align2_weight 3. --align3_weight 3. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.99 --load_from work_dirs/uniflowtok/debug22/checkpoints/epoch_0049.pth > uniflowtok23.out & # noise uniform & mask 0.7 uniform.


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name dino_barlowtwin --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.6 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 8 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --byol_weight 10.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --byol_weight 10.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name btdiff --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.3 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --diffbyol_weight 1.0 --byol_weight 30.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.btdiff.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name btdiff2 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.3 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --diffbyol_weight 1.0 --byol_weight 30.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.btdiff2.out & # l1 nondiag bt

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name btdiff3 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.3 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --diffbyol_weight 1.0 --byol_weight 300.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.btdiff3.out & 


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name btdiff4 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.0001 --diff_leak 1.0  --diffbyol_weight 0.1 --byol_weight 1.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.btdiff4.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name btdiff5 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0. --diff_leak 0.  --diffbyol_weight 0.01 --byol_weight 1.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.btdiff5.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name btdiff6 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0. --diff_leak 0.  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.btdiff6.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0. --diff_leak 0.  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov2 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0. --diff_leak 0.  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov2.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov3 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0. --diff_leak 0.  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov3.out & # new time emb.

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov4 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0. --diff_leak 0.  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov4.out & # encoder label

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.001 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov5.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov6 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 4. --reconstruction_weight 4 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1000 > 1dtok.cov6.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov7 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 1 --cos_weight 1. --diff_weight 0.0001 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov7.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov8 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 1 --cos_weight 0. --diff_weight 0.0001 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov8.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name btdiff6_M --use_znorm --batch_size 512 --model FlowTok_MM --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0. --diff_leak 0.  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.btdiff6.M.out & 


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5M --use_znorm --batch_size 512 --model FlowTok_MM --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.001 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov5M.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5M_per --use_znorm --batch_size 512 --model FlowTok_MM --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 16. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.001 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 --resume_from work_dirs/1dtok/cov5M/checkpoints/epoch_0043.pth > 1dtok.cov5M_per.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 1 --cos_weight 1. --diff_weight 0.001 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov5.dino.out &


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino2 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.001 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 10.0 --align3_weight 10.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov5.dino2.out &


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino3 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 8 --cos_weight 1. --diff_weight 0.0001 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 10.0 --align3_weight 10.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov5.dino3.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino3_B --use_znorm --batch_size 512 --model FlowTok_BB --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 8 --cos_weight 1. --diff_weight 0.0001 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 10.0 --align3_weight 10.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 100 > 1dtok.cov5.dino3.B.out &


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino4 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 32 --extra_tokens 64 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 0. --diff_weight 0.0 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov5.dino4.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino4 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 32 --extra_tokens 96 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 0. --diff_weight 0.0 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov5.dino5.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino6 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 32 --cos_weight 0. --diff_weight 0.0 --diff_leak 1.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov5.dino6.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino7 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 8 --cos_weight 0. --diff_weight 0.1 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 10 > 1dtok.cov5.dino7.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino8 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 8 --cos_weight 0. --diff_weight 0.1 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 10 > 1dtok.cov5.dino8.out & # with ema_direction


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino9 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 8 --cos_weight 0. --diff_weight 0.1 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 10 > 1dtok.cov5.dino9.out & # with ema_direction

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino10 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.01 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 8 --cos_weight 0. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 10 > 1dtok.cov5.dino10.out & # with ema_direction

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino11 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 8 --cos_weight 0. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 10. --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 10 > 1dtok.cov5.dino11.out & # with ema_direction

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino12 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 32 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 1 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 64 --cos_weight 0. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 1 >> 1dtok.cov5.dino12.out & # with ema_direction

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino13 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 64 --cos_weight 0. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov5.dino13.out & # smaller ema, smaller noise, no align, smaller wd, smaller channels->collapse

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino14 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 64 --cos_weight 0. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov5.dino14.out & # smaller noise, no align, smaller wd, smaller channels, vis without EMA

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino16 --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 16 --extra_tokens 48 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 0.1 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.9995 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov5.dino16.out & # smaller noise, no align, smaller wd, smaller channels, vis without EMA, small bs, Matro Ratio = 0.1

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino17 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.1 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov5.dino17.out & # smaller noise, no align, smaller wd, smaller channels, vis without EMA, small bs, Matro Ratio = 0.1, succ


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino18 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov5.dino18.out & 

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino19 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1 > 1dtok.cov5.dino19.out &  # target model 0 mask, warmup diff_weight. noise still leading to collapse

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino20 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 >> 1dtok.cov5.dino20.out & # use denoise term

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino21 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 0. > 1dtok.cov5.dino21.out & # use diff only, no diff warmup

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino22 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.2 --denoise_weight 1.0 > 1dtok.cov5.dino22.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino23 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 >> 1dtok.cov5.dino23.out & # denoise also use z_align 

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino24 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.95 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 > 1dtok.cov5.dino24.out & # denoise also use z_align, small ema


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino25 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 > 1dtok.cov5.dino25.out & # ema_schedule 0-0.996 with 3 epoch

velocity predictor may be an intrinsic high-frequency operator. but x1 expectation predictor may be an intrinsic low-frequency operator.
 target encoder need to be clean data embedding. less noise

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino25M --use_znorm --batch_size 512 --model FlowTok_MM --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 > 1dtok.cov5.dino25M.out & # with cls head

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino26 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 > 1dtok.cov5.dino26.out & # linear cls head

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino27 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 32 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 > 1dtok.cov5.dino27.out & # dino26 with larger width


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino28 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 64 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 > 1dtok.cov5.dino28.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino28_e4d8 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 64 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 > 1dtok.cov5.dino28_e4d8.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino29 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 64 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 > 1dtok.cov5.dino29.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino30 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 >> 1dtok.cov5.dino30.out & # 32 * 16, more Matro

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino31 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 >> 1dtok.cov5.dino31.out & # 32 * 16, more Matro, nouse

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino32 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 >> 1dtok.cov5.dino32.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino33 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 >> 1dtok.cov5.dino33.out & # no extra tokens, 2d embedding

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino34 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 >> 1dtok.cov5.dino34.out & # 2d embedding, enc-dec align, no perceptron


CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 nohup torchrun --nproc_per_node=6 main_flowtok.py --project 1dtok --exp_name cov5_dino35 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 > 1dtok.cov5.dino35.out & # with dino aug


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino37 --use_znorm --batch_size 1024 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 16 --cos_weight 1. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.1 --denoise_weight 1 >> 1dtok.cov5.dino37.out & # with dino aug

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino38 --use_znorm --batch_size 1024 --model FlowTok_SS --token_channels 4 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 16 --cos_weight 1. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.05 --denoise_weight 1 > 1dtok.cov5.dino38.out & # with dino aug

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino39 --use_znorm --batch_size 512 --model FlowTok_MM --token_channels 4 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 16 --cos_weight 1. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.996 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.01 --denoise_weight 1 > 1dtok.cov5.dino39.out & # with dino aug, with lognorm transport, Msize

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name cov5_dino40 --use_znorm --batch_size 512 --model FlowTok_MM --token_channels 4 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.01 --denoise_weight 1 > 1dtok.cov5.dino40.out & # with dino aug, with lognorm transport, Msize, with time reweight reconloss, no diffweight schedule, ema warmup 30 epoch

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino40B --use_znorm --batch_size 512 --model FlowTok_BB --token_channels 4 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vitb16-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vitb16-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 0.01 --denoise_weight 1 > 1dtok.cov5.dino40B.out & 

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino41 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 1 > 1dtok.cov5.dino41_detachflow.out & # warmup too long


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino42 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 1 > 1dtok.cov5.dino42_detachflow.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino43 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 1 > 1dtok.cov5.dino43_detachflow.out & # weighted mean

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino44 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 1 > 1dtok.cov5.dino44_detachflow.out & # 2*t weighted mean


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino45 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 1 > 1dtok.cov5.dino45_detachflow.out & # tail match

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino46 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.0 --diff_weight 1.0 --denoise_weight 1 > 1dtok.cov5.dino46_detachflow.out & # tail match with same head

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino47 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.0 --diff_weight 1.0 --denoise_weight 1 --head_layer 2 > 1dtok.cov5.dino47_detachflow.out & # with dit layer


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino48 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 >> 1dtok.cov5.dino48_detachflow.out & # with align_neg

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino48_finetune --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --load_from work_dirs/1dtok/cov5_dino48/checkpoints/epoch_0076.pth --train_decoder_only > 1dtok.cov5.dino48_detachflow.finetune.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino48_finetune2 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0. --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --load_from work_dirs/1dtok/cov5_dino48/checkpoints/epoch_0076.pth --train_decoder_only > 1dtok.cov5.dino48_detachflow.finetune2.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino48_finetune3 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.1 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --load_from work_dirs/1dtok/cov5_dino48/checkpoints/epoch_0076.pth --train_decoder_only > 1dtok.cov5.dino48_detachflow.finetune3.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino49 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.01 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 >> 1dtok.cov5.dino49_detachflow.out & # with less cov loss, perceptual loss, larger weight decay
# cov 0.003 lead to collapse

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino50 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 0.01 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 > 1dtok.cov5.dino50_detachflow.out & # with all weighted loss. less cov

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino50 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 0.01 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 >> 1dtok.cov5.dino50_detachflow.out & # with all weighted loss. less cov


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino50B --use_znorm --batch_size 512 --model FlowTok_BB --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vitb16-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.1 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 0.01 --diff_weight 1.0 --denoise_weight 1 --head_layer 2 >> 1dtok.cov5.dino50_detachflowB.out &

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino51B --use_znorm --batch_size 512 --model FlowTok_BB --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vitb16-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 0.0001 --diff_weight 1.0 --denoise_weight 1 --head_layer 2 >> 1dtok.cov5.dino51_detachflowB.out & # diff head detach completely, very weak cov

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino51 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1e-4 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 > 1dtok.cov5.dino51_detachflow.out & # with all weighted loss. less cov


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino52 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.0 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1e-4 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 > 1dtok.cov5.dino52_detachflow.out & # with all weighted loss. less cov, no vf align


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino53 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.0 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 1e-4 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --resume_from work_dirs/1dtok/cov5_dino52/checkpoints/epoch_0069.pth > 1dtok.cov5.dino53_detachflow.out & # with all weighted loss. less cov, no vf align, less ema

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino52B --use_znorm --batch_size 512 --model FlowTok_BB --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.0 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --cov_weight 1e-4 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 > 1dtok.cov5.dino52B.out & # with all weighted loss. less cov, no vf align

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino54 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.0 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.999 --warmup_rate 0.01 --cov_weight 1e-4 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 > 1dtok.cov5.dino54_detachflow.out & # with all weighted loss. less cov, no vf align, no align neg amax

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino55 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.0 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 5e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 > 1dtok.cov5.dino55_detachflow.out & # with all weighted loss. less cov, no vf align, no align neg amax, no cov neg amax


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino56 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 0. --reconstruction_weight 0 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.0 --align3_weight 0.1 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 >> 1dtok.cov5.dino56_detachflow.out & # with all weighted loss. less cov, no vf align, no align neg amax, no cov neg amax, strong cls


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino56_lpips --use_znorm --batch_size 128 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 199 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 1 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 0.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --resume_from work_dirs/1dtok/cov5_dino56/checkpoints/epoch_0099.pth > 1dtok.cov5.dino56_lpips.out &


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino57 --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 30 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 1 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 >> 1dtok.cov5.dino57.out 


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino58 --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 20 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 >> 1dtok.cov5.dino58.out # no dino perceptual, recon weight schedule

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino59 --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 30 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 >> 1dtok.cov5.dino59.out # dino perceptual, recon weight schedule

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino59 --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 30 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --evaluate --resume_from work_dirs/1dtok/cov5_dino59/checkpoints/epoch_0035.pth --cfg 7.5 > 1dtok.cov5.dino59.evaluate.out # dino perceptual, recon weight schedule

# epoch 30, FID=13.44, IS=97.51626 ± 1.164315
with tensorflow FID=14.547668385462487, sFID: 12.722791177111503, Inception Score: 99.98895263671875
# epoch 35, FID= 12.95909, IS=103.9325 ± 1.351217
# with cfg=7.5,FID= IS = 299.8393 ± 5.488927
tensorflow IS=318.45660400390625, FID: 10.577198584721998
# epoch 40, FID =15.1896, IS=105.1374 ± 2.214923
# epoch 45, FID=15.7860, IS=104.7819 ± 2.041913

# first l2/l1 to keep similar, than perceptual to make clear, last gan to alleviate specific patterns caused by attack perceptual

# diffweight cannot be 0.2



nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino59_ft --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 8 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 30 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 0. --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --train_decoder_only --load_from work_dirs/1dtok/cov5_dino59/checkpoints/epoch_0035.pth --online_eval --eval_freq 5 >> 1dtok.cov5.dino59.ft.out & # dino perceptual, recon weight schedule


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino60 --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 >> 1dtok.cov5.dino60.out # wider input channels, more lpips epoch

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino60ft --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 1e-4 --ema_rate 0.99 --warmup_rate 0.0 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --train_decoder_only --load_from work_dirs/1dtok/cov5_dino60/checkpoints/epoch_0046.pth --blr 1e-5 > 1dtok.cov5.dino60ft.out & # wider input channels, more lpips epoch


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino60ft --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 1e-4 --ema_rate 0.99 --warmup_rate 0.0 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --train_decoder_only --resume_from work_dirs/1dtok/cov5_dino60ft/checkpoints/epoch_0004.pth --blr 1e-5 --evaluate --cfg 13.5 > 1dtok.cov5.dino60ft.eval.out & # wider input channels, more lpips epoch

# 60ft
# epoch 4 Inception Score: 96.6758 ± 2.029309, Frechet Inception Distance: 12.28914
# tensorflow Inception Score: 98.96265411376953, FID: 13.441469912172636, sFID: 11.74361590346166
# epoch 5 cfg 7.5 Inception Score: 303.217 ± 3.752868, Frechet Inception Distance: 10.00291
# tensor flow IS 322.094482421875, FID: 8.02, sFID: 12.27
# cfg 10 'inception_score_mean': 304.3106646359037, 'inception_score_std': 4.4929716496282, 'frechet_inception_distance': 9.748823943538753}
tensorflow Inception Score: 323.23419189453125, FID: 7.873241753771197, sFID: 13.16910413079654
# cfg 4 {'inception_score_mean': 263.48007482358287, 'inception_score_std': 2.7667831563833967, 'frechet_inception_distance': 9.52615309361363}
tensorflow Inception Score: 278.4486999511719, FID: 7.893005357547281, sFID: 11.063786961827077
# cfg 13.5 Inception Score: 288.1404 ± 5.148139, Frechet Inception Distance: 9.474684
tensorflow  Inception Score: 305.484619140625, FID: 7.893493515264595, sFID: 14.154982185282847
# 60
# epoch 47 Inception Score: 92.6619 ± 2.285844, Frechet Inception Distance: 12.98564
# tensorflow Inception Score: 94.75444030761719, FID: 14.301043978106463, sFID: 11.888407514422624


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino60 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 1e-4 --ema_rate 0.99 --warmup_rate 0.0 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --load_from work_dirs/1dtok/cov5_dino60/checkpoints/epoch_0046.pth --blr 1e-5 --evaluate > 1dtok.cov5.dino60.eval.out & 


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino61 --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 60 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --resume_from work_dirs/1dtok/cov5_dino60/checkpoints/epoch_0039.pth >> 1dtok.cov5.dino61.out # wider input channels, more lpips epoch


nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino61 --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 60 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --resume_from work_dirs/1dtok/cov5_dino61/checkpoints/epoch_0087.pth --evaluate > 1dtok.cov5.dino61.eval.out & # wider input channels, more lpips epoch

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino61ft --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 1e-4 --ema_rate 0.99 --warmup_rate 0.0 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --train_decoder_only --load_from work_dirs/1dtok/cov5_dino61/checkpoints/epoch_0087.pth --blr 1e-5 > 1dtok.cov5.dino61ft.out & # wider input channels, more lpips epoch
nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino61ft2 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 1e-4 --ema_rate 0.99 --warmup_rate 0.0 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --train_decoder_only --load_from work_dirs/1dtok/cov5_dino61/checkpoints/epoch_0087.pth --blr 1e-5 > 1dtok.cov5.dino61ft2.out & # wider input channels, more lpips epoch
nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino61ft2 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.0 --noise_ratio 0.0 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 1e-4 --ema_rate 0.99 --warmup_rate 0.0 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --train_decoder_only --blr 1e-5 --evaluate > 1dtok.cov5.dino61ft2.eval.out & # wider input channels, more lpips epoch
nohup torchrun --nproc_per_node=8 --master-port 29502 main_flowtok.py --project 1dtok --exp_name cov5_dino61ft --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 1e-4 --ema_rate 0.99 --warmup_rate 0.0 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --train_decoder_only --blr 1e-5 --evaluate --cfg 7.5 > 1dtok.cov5.dino61ft.eval.out & # wider input channels, more lpips epoch
# 61
# epoch 87, Inception Score: 102.267 ± 1.999295, Frechet Inception Distance: 11.78183
tensorflow Inception Score: 104.941650390625, FID: 12.995180691514008, sFID: 12.626880084525851
# epoch 65, Inception Score: 97.36513 ± 1.048829, Frechet Inception Distance: 12.10361
# ft mask ratio??
# 61 ft
# Inception Score: 106.2549 ± 2.51775, Frechet Inception Distance: 10.96997
# tensorflow Inception Score: 109.07130432128906, FID: 11.98455701809064, sFID: 12.115195554907132
# cfg=7.5, Inception Score: 313.7337 ± 4.266563, Frechet Inception Distance: 9.117566
# tensorflow Inception Score: 333.7412109375, FID: 7.0004160203013726, sFID: 11.573844563767693
# 61 ft2 (No mask)
# Inception Score: 96.0587 ± 2.087429 Frechet Inception Distance: 12.62559

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino62 --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 32 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 4e-2 --allwd --ema_rate 0.99 --warmup_rate 0.05 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 >> 1dtok.cov5.dino62.out # wider input channels, more lpips epoch

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino62ft --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 32 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.00 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --train_decoder_only --load_from work_dirs/1dtok/cov5_dino62/checkpoints/epoch_0049.pth --blr 1e-5  >> 1dtok.cov5.dino62ft.out # wider input channels, more lpips epoch

nohup torchrun --nproc_per_node=8 main_flowtok.py --project 1dtok --exp_name cov5_dino62ft --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 32 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.001 --epochs 200 --discriminator_start_epoch 40 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_leak 0.0  --diffbyol_weight 0.0 --byol_weight 0.0 --align1_weight 0.1 --align2_weight 1.0 --align3_weight 0.1 --perceptual_loss lpips --weight_decay 1e-4 --allwd --ema_rate 0.999 --warmup_rate 0.00 --cov_weight 1e-2 --diff_weight 1.0 --denoise_weight 1 --head_layer 1 --train_decoder_only --blr 1e-5 --evaluate  --resume_from work_dirs/1dtok/cov5_dino62ft/checkpoints/epoch_0014.pth > 1dtok.cov5.dino62ft.eval.out # wider input channels, more lpips epoch

14 epoch: Inception Score: 80.88148 ± 1.557903, Frechet Inception Distance: 14.87338

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16f_sp --use_znorm --batch_size 512 --model FlowTok_SpSp --token_channels 16 --extra_tokens 32 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 0.001 --diff_leak 0.0  --diffbyol_weight 1 --byol_weight 1. --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodinoL.64t16sp.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16f --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 0.0 --diff_leak 0.0  --diffbyol_weight 1 --byol_weight 1 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16f.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16f_anchor --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 0.0 --diff_leak 0.0  --diffbyol_weight 1 --byol_weight 1 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16f.anchor.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16f_anchor_l1 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 4 --cos_weight 0. --diff_weight 0.0 --diff_leak 0.0  --diffbyol_weight 1 --byol_weight 1 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16f.anchor.l1.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16f_diff1 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 1.0 --diff_leak 0.  --diffbyol_weight 1 --byol_weight 1 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16f_diff1.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16f_diff2 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 0.1 --diff_leak 0.  --diffbyol_weight 1 --byol_weight 1 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16f_diff2.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16f_diff3 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 0.1 --diff_leak 0.  --diffbyol_weight 1 --byol_weight 2. --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16f_diff3.out & 


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16f_diff4 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 0.1 --diff_leak 0.01  --diffbyol_weight 1 --byol_weight 3. --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16f_diff4.out & 


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16f_diff5 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 0. --diff_weight 0.1 --diff_leak 0.0001  --diffbyol_weight 1 --byol_weight 3. --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16f_diff5.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_16t32 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 32 --extra_tokens 16 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --byol_weight 10.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.16t32.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16_convnextloss --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --byol_weight 10.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-convnext-tiny-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16.convnextloss.out & 

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name nodino_64t16_lpips --use_znorm --batch_size 256 --model FlowTok_SS --token_channels 16 --extra_tokens 64 --mask_ratio 0.7 --noise_ratio 0.003 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 0 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 2. --reconstruction_weight 64 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --byol_weight 10.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss lpips --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 > 1dtok.nodino.64t16.lpips.out & 


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name dino_barlowtwin_finetune --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 8 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 100.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --load_from work_dirs/1dtok/dino_barlowtwin/checkpoints/epoch_0049.pth > 1dtok.finetune.out & 


CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name dino_barlowtwin_finetune2 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.1 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 4 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 1.0 --diff_leak 1.0  --byol_weight 100.0 --align1_weight 1.0 --align2_weight 1.0 --align3_weight 1.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --load_from work_dirs/1dtok/dino_barlowtwin/checkpoints/epoch_0049.pth > 1dtok.finetune2.out &

CUDA_VISIBLE_DEVICES=1,2,3,4,5,6,7 nohup torchrun --nproc_per_node=7 main_flowtok.py --project 1dtok --exp_name dino_barlowtwin_finetune3 --use_znorm --batch_size 512 --model FlowTok_SS --token_channels 16 --extra_tokens 32 --mask_ratio 0.6 --noise_ratio 0.00 --epochs 200 --discriminator_start_epoch 100 --dino_path dinov3-vits16plus-pretrain-lvd1689m/ --align_layers 4 --align_startlayer 0 --head_layer 0 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 3.0 --perceptual_weight 1. --reconstruction_weight 16 --cos_weight 1. --diff_weight 0.1 --diff_leak 1.0  --byol_weight 10.0 --align1_weight 0.0 --align2_weight 0.0 --align3_weight 0.0 --perceptual_loss dinov3-vits16plus-pretrain-lvd1689m/ --weight_decay 1e-2 --allwd --ema_rate 0.99 --warmup_rate 0.01 --load_from work_dirs/1dtok/dino_barlowtwin/checkpoints/epoch_0049.pth > 1dtok.finetune3.out & 

# larger Image Head is helpful
# l1 vs l2

l1 provide force for even good fitting samples, benefit mask training.

l1 perceptual loss is not good.

# bt loss with diffusion loss

compete for geometry: bt loss define a geometry, diffusion loss also, dino align loss also.

bt weight > 5 also makes reconstruction slow.

align layer 4 is better than align layer 2

nohup torchrun --nproc_per_node=1 main_flowtok.py --project flowtok --exp_name flowtok_byol --use_znorm --batch_size 224 --model FlowTok_SS --token_channels 32 --extra_tokens 1 --mask_ratio 0.7 --noise_ratio 0.4 --epochs 100 --discriminator_start_epoch 50 --perceptual_weight 1. --reconstruction_weight 16 --diff_weight 0.01 --diff_leak 1.0 --denoise_weight 0.01 --denoise_leak 1.0 --warmup_rate 0.01 --data_path /data/imagenet/train --auto_resume  --vis_freq 1 --grad_clip 1.0 --allwd --cov_weight 0. --byol_weight 1 --diffbyol_weight 1 --vis_only

nohup torchrun --nproc_per_node=8 main_contrast.py --project contrast --exp_name simcov1.0 --use_znorm --batch_size 256 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 10 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type simcov1.0 --contrast_weight 0.01 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth >> contrast.simcov1.0.out & 

nohup torchrun --nproc_per_node=8 main_contrast.py --project contrast --exp_name simcov0.3 --use_znorm --batch_size 224 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 0 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type simcov0.3 --contrast_weight 0.1 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth --discriminator_weight 0.5 --d_loss_weight 1.0 > contrast.simcov0.3.out & 

nohup torchrun --nproc_per_node=8 main_contrast.py --project contrast --exp_name mococov0.3 --use_znorm --batch_size 192 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 0 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type mococov0.3 --contrast_weight 0.1 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth > contrast.mococov0.3.out & 

nohup torchrun --nproc_per_node=8 main_contrast.py --project contrast --exp_name emamococov0.3 --use_znorm --batch_size 192 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 0 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type emamococov0.3 --contrast_weight 0.1 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth > contrast.emamococov0.3.out & 

nohup torchrun --nproc_per_node=8 main_contrast.py --project contrast --exp_name lmoco0.05 --use_znorm --batch_size 224 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 0 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type lmoco0.05 --contrast_weight 0.01 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth > contrast.lmoco0.05.out &

nohup torchrun --nproc_per_node=8 main_contrast.py --project contrast --exp_name lmoco0.03 --use_znorm --batch_size 224 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 0 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type lmoco0.03 --contrast_weight 0.01 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth > contrast.lmoco0.03.out &

nohup torchrun --nproc_per_node=8 main_contrast.py --project contrast --exp_name ldisp0.05 --use_znorm --batch_size 224 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 0 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type ldisp0.05 --contrast_weight 0.001 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth > contrast.ldisp0.05.out &

nohup torchrun --nproc_per_node=8 main_contrast.py --project contrast --exp_name acccov --use_znorm --batch_size 224 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 0 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type acccov --contrast_weight 0.1 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth --max_alpha 0.3 --contrast_buffer 30 > contrast.acccov.out &

nohup torchrun --nproc_per_node=8 main_contrast.py --project contrast --exp_name acccov0.6 --use_znorm --batch_size 224 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 0 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type acccov --contrast_weight 0.1 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth --max_alpha 0.6 --contrast_buffer 30 > contrast.acccov0.6.out &


CUDA_VISIBLE_DEVICES=2,3,4,5,6,7 nohup torchrun --nproc_per_node=6 main_contrast.py --project contrast --exp_name lacccov0.3 --use_znorm --batch_size 224 --model detok_BB --gamma 1.0 --mask_ratio 0.0 --epochs 50 --discriminator_start_epoch 0 --perceptual_weight 1. --vis_freq 1 --warmup_rate 0.02 --data_path /data/imagenet/train --cons_type lacccov --contrast_weight 0.1 --auto_resume --load_from released_model/detok-BB-gamm3.0-m0.7.pth --max_alpha 0.3 --contrast_buffer 30 > contrast.lacccov.out &


CUDA_VISIBLE_DEVICES=0 nohup python precompute.py --batch_size 2048 --model detok_BB --use_znorm --load_from work_dirs/contrast/acccov/checkpoints/epoch_0032.pth --exp_name acccov --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data/imagenet/train/ > precompute.acccov.out &

CUDA_VISIBLE_DEVICES=3 nohup python precompute.py --batch_size 2048 --model detok_BB --use_znorm --load_from work_dirs/contrast/acccov0.6/checkpoints/epoch_0010.pth --exp_name acccov0.6 --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data/imagenet/train/ > precompute.acccov0.6.out &

CUDA_VISIBLE_DEVICES=1 nohup python precompute.py --batch_size 2048 --model detok_BB --use_znorm --load_from work_dirs/contrast/emamococov0.3/checkpoints/epoch_0017.pth --exp_name emamococov --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data/imagenet/train/ > precompute.emamococov.out &

CUDA_VISIBLE_DEVICES=2 nohup python precompute.py --batch_size 2048 --model detok_BB --use_znorm --load_from work_dirs/contrast/simcov0.3/checkpoints/epoch_0032.pth --exp_name simcov --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data/imagenet/train/ > precompute.simcov.out &

CUDA_VISIBLE_DEVICES=0 nohup python precompute.py --batch_size 2048 --model detok_BB --use_znorm --load_from work_dirs/contrast/lmoco0.05/checkpoints/epoch_0008.pth --exp_name lmoco0.05 --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data/imagenet/train/ > precompute.lmoco0.05.out &


CUDA_VISIBLE_DEVICES=0 nohup python precompute.py --batch_size 2048 --model FlowTok_SS --use_znorm --load_from work_dirs/flowtok/flowtok_byol/checkpoints/epoch_0099.pth --exp_name flowtok --gamma 0.0 --mask_ratio 0.0 --noise_ratio 0.0 --blr 5e-5 --data_path /data/imagenet/train/ --token_channels 32 --extra_tokens 1 > precompute.byol.out &

CUDA_VISIBLE_DEVICES=0,1 nohup torchrun --master_port=15901 --nproc_per_node=2 main_diffusion.py --project SiTS --exp_name acccov --batch_size 512 --epochs 100 --use_aligned_schedule --noise_schedule linear --tokenizer detok_BB --use_znorm --no_prenorm --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/acccov/checkpoints/epoch_0032.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.acccov.precompute.safetensors  > SiTS.acccov.out &

CUDA_VISIBLE_DEVICES=2,3 nohup torchrun --master_port=15902 --nproc_per_node=2 main_diffusion.py --project SiTS --exp_name acccov0.6 --batch_size 512 --epochs 100 --use_aligned_schedule --noise_schedule linear --tokenizer detok_BB --use_znorm --no_prenorm --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/acccov0.6/checkpoints/epoch_0010.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.acccov0.6.precompute.safetensors  > SiTS.acccov0.6.out &

CUDA_VISIBLE_DEVICES=4,5 nohup torchrun --master_port=15903 --nproc_per_node=2 main_diffusion.py --project SiTS --exp_name emamococov --batch_size 512 --epochs 100 --use_aligned_schedule --noise_schedule linear --tokenizer detok_BB --use_znorm --no_prenorm --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/emamococov0.3/checkpoints/epoch_0017.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.emamococov.precompute.safetensors  > SiTS.emamococov.out &

CUDA_VISIBLE_DEVICES=6,7 nohup torchrun --master_port=15904 --nproc_per_node=2 main_diffusion.py --project SiTS --exp_name simcov --batch_size 512 --epochs 100 --use_aligned_schedule --noise_schedule linear --tokenizer detok_BB --use_znorm --no_prenorm --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/simcov0.3/checkpoints/epoch_0032.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.simcov.precompute.safetensors  > SiTS.simcov.out &

CUDA_VISIBLE_DEVICES=0,1 nohup torchrun --master_port=15904 --nproc_per_node=2 main_diffusion.py --project SiTS --exp_name lmoco0.05 --batch_size 512 --epochs 100 --use_aligned_schedule --noise_schedule linear --tokenizer detok_BB --use_znorm --no_prenorm --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/lmoco0.05/checkpoints/epoch_0008.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.lmoco0.05.precompute.safetensors  > SiTS.lmoco0.05.out &

CUDA_VISIBLE_DEVICES=0,1 nohup torchrun --master_port=15904 --nproc_per_node=2 main_diffusion.py --project SiTS --exp_name byol --batch_size 512 --epochs 100 --use_aligned_schedule --noise_schedule linear --tokenizer FlowTok_SS --token_channels 32 --extra_tokens 1  --use_znorm --no_prenorm --use_ema_tokenizer  --load_tokenizer_from work_dirs/flowtok/flowtok_byol/checkpoints/epoch_0099.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/FlowTok_SS.flowtok.precompute.safetensors  > SiTS.byol.out &


CUDA_VISIBLE_DEVICES=0 nohup python precompute.py --batch_size 256 --model vavae --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data1/prune/imagenet/train >  vavae.out &
CUDA_VISIBLE_DEVICES=1 nohup python precompute.py --batch_size 256 --model sdvae  --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data1/prune/imagenet/train >  sdvae.out &

CUDA_VISIBLE_DEVICES=1 nohup python precompute.py --batch_size 256 --model marvae  --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data1/prune/imagenet/train >  marvae.out &
CUDA_VISIBLE_DEVICES=0 nohup python precompute.py --batch_size 256 --model eqvae  --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data1/prune/imagenet/train >  eqvae.out &

### 2. Generative Model Training

Train MAR-base (100 epochs):
```bash
tokenizer_project=tokenizer_training
tokenizer_exp_name=detokBB-g3.0-m0.7-200ep-decoder_ft-100ep
project=gen_model_training
exp_name=mar_base-${tokenizer_exp_name}
batch_size=32  # global batch size = batch_size x num_nodes x 8 = 1024 
num_nodes=4
epochs=100

torchrun --nproc_per_node=8 --nnodes=$num_nodes --node_rank=${NODE_RANK} --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} \
    main_diffusion.py \
    --project $project --exp_name $exp_name --auto_resume \
    --batch_size $batch_size --epochs $epochs --use_aligned_schedule \
    --tokenizer detok_BB --use_ema_tokenizer --collect_tokenizer_stats \
    --stats_key $tokenizer_exp_name --stats_cache_path work_dirs/stats.pkl \
    --load_tokenizer_from work_dirs/$tokenizer_project/$tokenizer_exp_name/checkpoints/latest.pth \
    --model MAR_base --no_dropout_in_mlp \
    --diffloss_d 6 --diffloss_w 1024 \
    --num_sampling_steps 100 --cfg 4.0 \
    --cfg_list 3.0 3.5 3.7 3.8 3.9 4.0 4.1 4.3 4.5 \
    --vis_freq 50 --eval_bsz 256 \
    --data_path ./data/imagenet/train \
    --entity $YOUR_WANDB_ENTITY --enable_wandb
```

Train SiT-base (100 epochs):
```bash
tokenizer_project=tokenizer_training
tokenizer_exp_name=detokBB-g3.0-m0.7-200ep-decoder_ft-100ep
project=gen_model_training
exp_name=sit_base-${tokenizer_exp_name}
batch_size=32
num_nodes=4
epochs=100

torchrun --nproc_per_node=8 --nnodes=$num_nodes --node_rank=${NODE_RANK} --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} \
    main_diffusion.py \
    --project $project --exp_name $exp_name --auto_resume \
    --batch_size $batch_size --epochs $epochs --use_aligned_schedule \
    --tokenizer detok_BB --use_ema_tokenizer --collect_tokenizer_stats \
    --stats_key $tokenizer_exp_name --stats_cache_path work_dirs/stats.pkl \
    --load_tokenizer_from work_dirs/$tokenizer_project/$tokenizer_exp_name/checkpoints/latest.pth \
    --model SiT_base \
    --num_sampling_steps 250 --cfg 1.6 \
    --cfg_list 1.3 1.4 1.5 1.6 1.7 1.8 1.9 2.0 \
    --vis_freq 50 --eval_bsz 256 \
    --data_path ./data/imagenet/train \
    --entity $YOUR_WANDB_ENTITY --enable_wandb
```

CUDA_VISIBLE_DEVICES=7 nohup torchrun --master_port=15904 --nproc_per_node=1 main_diffusion.py --project SiTS --exp_name covbyol --batch_size 1024 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_znorm --no_prenorm --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/covbyol/checkpoints/epoch_0024.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.covbyol.precompute.safetensors  > SiTS.covbyol.out &

CUDA_VISIBLE_DEVICES=0 nohup torchrun --master_port=15904 --nproc_per_node=1 main_diffusion.py --project SiTS --exp_name jac_znorm_bn_ep4 --auto_resume --batch_size 1024 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_znorm --no_prenorm --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/jac_pretrain_bn/checkpoints/epoch_0004.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.jac_znorm_bn_ep4.precompute.safetensors > SiTS.jac_znorm_bn_ep4.out &


CUDA_VISIBLE_DEVICES=0 nohup torchrun --master_port=15904 --nproc_per_node=1 main_diffusion.py --project SiTS --exp_name jac_znorm_ep4 --auto_resume --batch_size 1024 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_znorm --no_prenorm --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/jac_pretrain/checkpoints/epoch_0004.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.jac_znorm_ep4.precompute.safetensors > SiTS.jac_znorm_ep4.out &

CUDA_VISIBLE_DEVICES=3 nohup torchrun --master_port=15904 --nproc_per_node=1 main_diffusion.py --project SiTS --exp_name x0x1_pretrain_15 --auto_resume --batch_size 1024 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/x0x1_pretrain_noln_finetune15/checkpoints/epoch_0007.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.x0x1_pretrain_15.precompute.safetensors > SiTS.x0x1_pretrain_15.out &


CUDA_VISIBLE_DEVICES=7 nohup torchrun --master_port=15904 --nproc_per_node=1 main_diffusion.py --project SiTS --exp_name x0x1_ep1 --auto_resume --batch_size 1024 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/x0x1/checkpoints/epoch_0001.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.x0x1_ep1.precompute.safetensors > SiTS.x0x1_ep1.out &

CUDA_VISIBLE_DEVICES=5 nohup torchrun --master_port=15906 --nproc_per_node=1 main_diffusion.py --project SiTS --exp_name x0x1_ep0 --auto_resume --batch_size 1024 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/x0x1/checkpoints/epoch_0000.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.x0x1_ep0.precompute.safetensors > SiTS.x0x1_ep0.out &



CUDA_VISIBLE_DEVICES=5 nohup torchrun --master_port=15907 --nproc_per_node=1 main_diffusion.py --project SiTS --exp_name x0x1_ep3 --auto_resume --batch_size 1024 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/x0x1/checkpoints/epoch_0003.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.x0x1_ep3.precompute.safetensors > SiTS.x0x1_ep3.out &

CUDA_VISIBLE_DEVICES=3 nohup torchrun --master_port=15905 --nproc_per_node=1 main_diffusion.py --project SiTS --exp_name baseline --auto_resume --batch_size 1024 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_ema_tokenizer  --load_tokenizer_from released_model/detok-BB-gamm3.0-m0.7.pth --model SiT_small --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.precompute.safetensors > SiTS.baseline.out &


CUDA_VISIBLE_DEVICES=1,3,5,7 nohup torchrun --master_port=15901 --nproc_per_node=4 main_diffusion.py --project SiTB --exp_name contrast --auto_resume --batch_size 512 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_ema_tokenizer  --load_tokenizer_from work_dirs/contrast/contrast_debug/checkpoints/epoch_0003.pth --model SiT_base --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.contrast.precompute.safetensors > SiTB.contrast.out &

CUDA_VISIBLE_DEVICES=0,2,4,6 nohup torchrun --nproc_per_node=4 main_diffusion.py --project SiTB --exp_name baseline --auto_resume --batch_size 512 --epochs 100 --use_aligned_schedule --tokenizer detok_BB --use_ema_tokenizer  --load_tokenizer_from released_model/detok-BB-gamm3.0-m0.7.pth --model SiT_base --num_sampling_steps 250 --vis_freq 10 --online_eval --eval_freq 10 --num_images 1000 --eval_bsz 256 --data_path precompute_latent/detok_BB.precompute.safetensors > SiTB.baseline.out &


### 3. Training with the released DeTok

Train MAR-base for 800 epochs using released tokenizer:
```bash
project=gen_model_training
exp_name=mar_base_800ep-detok-BB-gamm3.0-m0.7-decoder_tuned
batch_size=16  # global batch size = batch_size x num_nodes x 8 = 1024 
num_nodes=8
epochs=800

torchrun --nproc_per_node=8 --nnodes=$num_nodes --node_rank=${NODE_RANK} --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} \
    main_diffusion.py \
    --project $project --exp_name $exp_name --auto_resume \
    --batch_size $batch_size --epochs $epochs --use_aligned_schedule \
    --tokenizer detok_BB --use_ema_tokenizer --collect_tokenizer_stats \
    --stats_key detok-BB-gamm3.0-m0.7 --stats_cache_path released_model/stats.pkl \
    --load_tokenizer_from released_model/detok-BB-gamm3.0-m0.7-decoder_tuned.pth \
    --model MAR_base --no_dropout_in_mlp \
    --diffloss_d 6 --diffloss_w 1024 \
    --num_sampling_steps 100 --cfg 3.9 \
    --cfg_list 3.0 3.5 3.7 3.8 3.9 4.0 4.1 4.3 4.5 \
    --online_eval --vis_freq 80 --eval_bsz 256 \
    --data_path ./data/imagenet/train \
    --entity $YOUR_WANDB_ENTITY --enable_wandb
```

Train MAR-large for 800 epochs:
```bash
project=gen_model_training
exp_name=mar_large_800ep-detok-BB-gamm3.0-m0.7-decoder_tuned
batch_size=16
num_nodes=8
epochs=800

torchrun --nproc_per_node=8 --nnodes=$num_nodes --node_rank=${NODE_RANK} --master_addr=${MASTER_ADDR} --master_port=${MASTER_PORT} \
    main_diffusion.py \
    --project $project --exp_name $exp_name --auto_resume \
    --batch_size $batch_size --epochs $epochs --use_aligned_schedule \
    --tokenizer detok_BB --use_ema_tokenizer --collect_tokenizer_stats \
    --stats_key detok-BB-gamm3.0-m0.7 --stats_cache_path released_model/stats.pkl \
    --load_tokenizer_from released_model/detok-BB-gamm3.0-m0.7-decoder_tuned.pth \
    --model MAR_large --no_dropout_in_mlp \
    --diffloss_d 8 --diffloss_w 1280 \
    --num_sampling_steps 100 --cfg 3.4 \
    --cfg_list 3.0 3.2 3.3 3.4 3.5 3.6 3.7 3.8 3.9 \
    --online_eval --vis_freq 80 --eval_bsz 256 \
    --data_path ./data/imagenet/train \
    --entity $YOUR_WANDB_ENTITY --enable_wandb
```

## Evaluation (ImageNet 256x256)

### Evaluate pretrained MAR-Base
```bash
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
    main_diffusion.py \
    --project mar_eval --exp_name mar_base_ep800 --auto_resume \
    --batch_size 64 --epochs 800 --use_aligned_schedule \
    --tokenizer detok_BB --use_ema_tokenizer --collect_tokenizer_stats \
    --stats_key detok-BB-gamm3.0-m0.7 --stats_cache_path released_model/stats.pkl \
    --load_tokenizer_from released_model/detok-BB-gamm3.0-m0.7-decoder_tuned.pth \
    --model MAR_base --no_dropout_in_mlp \
    --diffloss_d 6 --diffloss_w 1024 \
    --load_from released_model/mar_base.pth \
    --num_sampling_steps 100 --eval_bsz 256 --num_images 50000 --num_iter 256 --evaluate \
    --cfg 3.9 \
    --data_path ./data/imagenet/train
```

### Evaluate pretrained MAR-Large
```bash
torchrun --nproc_per_node=8 --nnodes=1 --node_rank=0 \
    main_diffusion.py \
    --project mar_eval --exp_name mar_large_ep800 --auto_resume \
    --batch_size 64 --epochs 800 --use_aligned_schedule \
    --tokenizer detok_BB --use_ema_tokenizer --collect_tokenizer_stats \
    --stats_key detok-BB-gamm3.0-m0.7 --stats_cache_path released_model/stats.pkl \
    --load_tokenizer_from released_model/detok-BB-gamm3.0-m0.7-decoder_tuned.pth \
    --model MAR_large --no_dropout_in_mlp \
    --diffloss_d 8 --diffloss_w 1280 \
    --load_from released_model/mar_large.pth \
    --num_sampling_steps 100 --eval_bsz 256 --num_images 50000 --num_iter 256 --evaluate \
    --cfg 3.4 \
    --data_path ./data/imagenet/train
```

FID-50k with CFG:
|cfg| MAR Model                    | FID-50K | Inception Score | #params | 
|---|------------------------------|---------|-----------------|---------|
|3.9| MAR-B + l-DeTok              | 1.61    | 289.7           | 208M    |
|3.9| MAR-B + l-DeTok (decoder_ft) | 1.55    | 291.0           | 208M    |
|3.4| MAR-L + l-DeTok              | 1.43    | 303.5           | 479M    |
|3.4| MAR-L + l-DeTok (decoder_ft) | 1.32    | 304.1           | 479M    |


**Note:** 
- Set `--cfg 1.0 --temperature 0.95` to evaluate without CFG for MAR-base and `--cfg 1.0 --temperature 0.97` for MAR-large
- Generation speed can be significantly increased by reducing the number of autoregressive iterations (e.g., `--num_iter 64`)

## Acknowledgements
We thank the authors of [MAE](https://github.com/facebookresearch/mae), [MAGE](https://github.com/LTH14/mage), [DiT](https://github.com/facebookresearch/DiT), [LightningDiT](https://github.com/hustvl/LightningDiT), [MAETok](https://github.com/Hhhhhhao/continuous_tokenizer) and [MAR](https://github.com/LTH14/mar) for their foundational work.

Our codebase builds upon several excellent open-source projects, including [MAR](https://github.com/LTH14/mar) and [1d-tokenizer](https://github.com/bytedance/1d-tokenizer). We are grateful to the communities behind them.

## Contact
This codebase has been cleaned up but has not undergone extensive testing. If you encounter any issues or have questions, please open a GitHub issue. We appreciate your feedback!