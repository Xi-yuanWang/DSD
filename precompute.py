"""
DeTok: Reconstruction model training script.
"""

import argparse
import datetime
import logging
import sys
import time

import torch
import torch.distributed

import utils.distributed as distributed
from utils.builders import (
    create_loss_module,
    create_optimizer_and_scaler,
    create_reconstruction_model,
    create_precompute_dataloader
)
from utils.misc import ckpt_resume, save_checkpoint
from utils.train_utils import precompute_encoding_flowtok

# performance optimizations
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

logger = logging.getLogger("DeTok")


def main(args: argparse.Namespace) -> int:

    # initialize data loaders
    data_loader_precompute = create_precompute_dataloader(args)

    # initialize models and optimizers
    model, ema_model = create_reconstruction_model(args)

    # get models without DDP wrapper
    model_wo_ddp = model.module if hasattr(model, "module") else model

    # resume from checkpoint if needed
    ckpt_resume(
        args, model_wo_ddp, None, None, ema_model,
        None, None, None
    )


    mean, y = precompute_encoding_flowtok(args, model, ema_model, data_loader_precompute, 0, None, use_ema=True)

    from safetensors.torch import save_file

    tensors = {
        "mean": mean,
        "y": y
    }
    save_file(tensors, f"precompute_latent/{args.model}.{args.exp_name}.precompute.safetensors")


def get_args_parser():
    parser = argparse.ArgumentParser("Reconstruction model training", add_help=False)

    # basic training parameters
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument("--batch_size", default=1024, type=int, help="Batch size per GPU for training")

    # model parameters
    parser.add_argument("--model", default="detok_BB", type=str)
    parser.add_argument("--use_znorm", action="store_true")
    parser.add_argument("--token_channels", default=16, type=int)
    parser.add_argument("--extra_tokens", default=1, type=int)
    parser.add_argument("--img_size", default=256, type=int)
    parser.add_argument("--patch_size", default=16, type=int)

    parser.add_argument("--mask_ratio", default=0.0, type=float)
    parser.add_argument("--noise_ratio", default=0.0, type=float)
    parser.add_argument("--gamma", default=0.0, type=float, help="noise standard deviation for training")
    parser.add_argument("--use_additive_noise", action="store_true")

    parser.add_argument("--no_load_ckpt", action="store_true")
    parser.add_argument("--train_decoder_only", action="store_true")
    parser.add_argument("--vis_only", action="store_true")

    # loss parameters
    parser.add_argument("--perceptual_loss", type=str, default="lpips-convnext_s-1.0-0.1")
    parser.add_argument("--perceptual_weight", default=1.0, type=float)
    parser.add_argument("--discriminator_start_epoch", default=20, type=int)
    parser.add_argument("--discriminator_weight", default=0.5, type=float)
    parser.add_argument("--kl_loss_weight", default=1e-6, type=float)

    # logging parameters
    parser.add_argument("--output_dir", default="./work_dirs")
    parser.add_argument("--print_freq", type=int, default=100)
    parser.add_argument("--eval_freq", type=int, default=10)
    parser.add_argument("--vis_freq", type=int, default=5)
    parser.add_argument("--save_freq", type=int, default=1)
    parser.add_argument("--last_elapsed_time", type=float, default=0.0)

    # checkpoint parameters
    parser.add_argument("--auto_resume", action="store_true")
    parser.add_argument("--resume_from", default=None, help="resume model weights and optimizer state")
    parser.add_argument("--load_from", type=str, default=None, help="load from pretrained model")
    parser.add_argument("--keep_n_ckpts", default=1, type=int, help="keep the last n checkpoints")
    parser.add_argument("--milestone_interval", default=100, type=int, help="keep checkpoints every n epochs")


    # evaluation parameters
    parser.add_argument("--num_images", default=50000, type=int, help="Number of images to evaluate on")
    parser.add_argument("--online_eval", action="store_true")
    parser.add_argument("--fid_stats_path", type=str, default="data/fid_stats/val_fid_statistics_file.npz")
    parser.add_argument("--keep_eval_folder", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--eval_bsz", type=int, default=256)

    # optimization parameters
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--blr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=0.0)
    parser.add_argument("--lr_sched", type=str, default="cosine", choices=["constant", "cosine"])
    parser.add_argument("--warmup_rate", type=float, default=0.25)
    parser.add_argument("--ema_rate", default=0.999, type=float)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--grad_clip", type=float, default=3.0)
    parser.add_argument("--grad_checkpointing", action="store_true", help="Use gradient checkpointing")
    parser.add_argument("--beta1", type=float, default=0.9, help="Beta1 for AdamW optimizer")
    parser.add_argument("--beta2", type=float, default=0.95, help="Beta2 for AdamW optimizer")

    # dataset parameters
    parser.add_argument("--use_cached_tokens", action="store_true")
    parser.add_argument("--data_path", default="./data/imagenet/train", type=str)
    parser.add_argument("--num_classes", default=1000, type=int)
    parser.add_argument("--class_of_interest", default=[207, 360, 387, 974, 88, 979, 417, 279], type=int, nargs="+")
    parser.add_argument("--num_workers", default=10, type=int)
    parser.add_argument("--pin_mem", action="store_true")
    parser.add_argument("--no_pin_mem", action="store_false", dest="pin_mem")
    parser.set_defaults(pin_mem=True)

    # system parameters
    parser.add_argument("--seed", default=1, type=int)

    # wandb parameters
    parser.add_argument("--project", default="lDeTok", type=str)
    parser.add_argument("--entity", default="YOUR_WANDB_ENTITY", type=str)
    parser.add_argument("--exp_name", default=None, type=str)
    parser.add_argument("--enable_wandb", action="store_true")

    return parser


if __name__ == "__main__":
    args = get_args_parser().parse_args()
    exit_code = main(args)
    sys.exit(exit_code)
