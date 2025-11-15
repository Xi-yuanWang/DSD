import argparse
import datetime
import json
import logging
import os
import pickle as pkl
import time
from typing import Any
from functools import partial

import numpy as np
import torch
import torch.distributed
import torch.nn.functional as F
import torch.utils.data
from torch import Tensor
import torch_fidelity
import torchvision
from PIL import Image, ImageFile
from torch.distributed import ReduceOp
from tqdm import tqdm, trange

import torch
import torch.nn as nn
from torch.nn import functional as F

import utils.distributed as dist
import utils.misc as misc
from utils.logger import MetricLogger, SmoothedValue, setup_logging, setup_wandb, WandbLogger
from typing import List, Literal
tqdm = partial(tqdm, dynamic_ncols=True)
ImageFile.LOAD_TRUNCATED_IMAGES = True
logger = logging.getLogger("DeTok")


def setup(args: argparse.Namespace):
    """setup distributed training, logging, and experiment configuration"""
    dist.enable_distributed()
    global logger

    if args.exp_name is None:
        args.exp_name = f"{datetime.datetime.now().strftime('%Y%m%d_%H%M')}_exp"

    base_dir = os.path.join(args.output_dir, args.project, args.exp_name)
    args.log_dir = base_dir
    args.ckpt_dir = os.path.join(base_dir, "checkpoints")
    args.vis_dir = os.path.join(base_dir, "visualization")
    args.eval_dir = os.path.join(base_dir, "eval")

    global_rank, world_size = dist.get_global_rank(), dist.get_world_size()
    args.world_size = world_size
    args.global_bsz = args.batch_size * world_size
    args.print_freq = 100 if args.global_bsz < 512 else args.print_freq

    misc.fix_random_seeds(args.seed + global_rank)

    args.warmup_epochs = int(getattr(args, "warmup_rate", 0) * args.epochs)

    wandb_logger = None
    if global_rank == 0:
        for path in [args.log_dir, args.ckpt_dir, args.vis_dir, args.eval_dir]:
            os.makedirs(path, exist_ok=True)

        if args.enable_wandb:
            wandb_logger = setup_wandb(
                args=args,
                entity=args.entity,
                project=args.project,
                name=args.exp_name,
                log_dir=args.log_dir,
            )

        setup_logging(output=args.log_dir, name="DeTok", rank0_log_only=True)
        logger.info(f"Logging to {args.log_dir}")
        json_config = json.dumps(args.__dict__, indent=4, sort_keys=True)
        logger.info(json_config)

        time_str = datetime.datetime.now().strftime("%Y%m%d_%H%M")
        json_path = os.path.join(args.log_dir, f"args_{time_str}.json")
        with open(json_path, "w") as f:
            json.dump(args.__dict__, f, indent=4)
        logger.info(f"Args saved to {json_path}")

    if getattr(args, "use_aligned_schedule", False):
        args.grad_clip = 0
        args.weight_decay = 0
        args.lr = 0.0002
        args.warmup_epochs = 0

    tokenizer = getattr(args, "tokenizer", None)
    if tokenizer:
        token_channels_map = {"vavae": 32, "maetok-b-128": 32, "sdvae": 4, "eqvae": 4}
        args.token_channels = token_channels_map.get(tokenizer, args.token_channels)
    return wandb_logger


@torch.inference_mode()
def vis_precompute_debug(
    args: argparse.Namespace,
    tokenizer: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
):
    for step, data_dict in enumerate(data_loader):
        # calibrate 1 epoch = 1000 iterations regardless of batch size

        x, labels = data_dict["img"], data_dict["label"]
        # x = tokenizer.mean_std_to_token(x.cuda())
        reconstructed_images = tokenizer.detokenize(x)
        reconstructed_images = dist.concat_all_gather(reconstructed_images).cpu()
        if dist.is_main_process():
            to_zip = []
            to_zip.append(reconstructed_images)
            interleaved_images = torch.cat(
                [torch.stack(tensors, dim=0) for tensors in zip(*to_zip)],
                dim=0,
            ).view(-1, *reconstructed_images.shape[1:])
            row_mult = 1 if len(to_zip) >= 8 else 4
            grid = torchvision.utils.make_grid(
                interleaved_images, nrow=len(to_zip) * row_mult, padding=8, pad_value=1
            )
            outpath = os.path.join(args.vis_dir, f"debug.jpg")
            torchvision.utils.save_image(grid, outpath)
            logger.info(f"Saved visualization at {outpath}")

        torch.distributed.barrier()
        torch.cuda.empty_cache()

        exit()

def train_one_epoch_generator_cache(
    args: argparse.Namespace,
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_scaler: misc.NativeScalerWithGradNormCount,
    wandb_logger: WandbLogger | None,
    epoch: int,
    ema_model: torch.nn.Module,
    tokenizer: torch.nn.Module | None = None,
):
    model.train(True)
    metric_file = os.path.join(args.log_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metric_file, prefetch=True)
    metric_logger.add_meter("lr", SmoothedValue(1, "{value:.6f}"))
    metric_logger.add_meter("samples/s/gpu", SmoothedValue(args.print_freq, "{avg:.2f}"))
    steps_per_epoch = len(data_loader)
    header = f"Epoch: [{epoch}]"
    logger.info(f"log dir: {args.log_dir}")
    start_time = time.perf_counter()

    for step, data_dict in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
        # calibrate 1 epoch = 1000 iterations regardless of batch size
        frac_epoch = step / steps_per_epoch + epoch  # fraction of the current epoch
        calib_global_step = int(frac_epoch * 1000)
        tokenization_time = 0.0

        x, labels = data_dict["img"], data_dict["label"]

        # x = tokenizer.mean_std_to_token(x)

        misc.adjust_learning_rate(optimizer, frac_epoch, args)
        # forward pass
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, labels)
            loss_value = loss.item()

        # backward pass
        grad_norm = loss_scaler(loss, optimizer, args.grad_clip, model.parameters())
        optimizer.zero_grad(set_to_none=True)

        # update ema model
        ema_model.step(model)

        torch.cuda.synchronize()

        # log metrics
        loss_value_reduced = dist.all_reduce_mean(loss_value)
        psnr = -10 * np.log10(loss_value_reduced)
        samples_per_second_per_gpu = args.batch_size * (step + 1) / (time.perf_counter() - start_time)
        samples_per_second = samples_per_second_per_gpu * args.world_size
        metric_logger.update(
            loss=loss_value_reduced,
            psnr=psnr,
            grad_norm=grad_norm,
            lr=optimizer.param_groups[0]["lr"],
            tokenization=tokenization_time,
            **{"samples/s/gpu": samples_per_second_per_gpu, "samples/s": samples_per_second},
        )
        if wandb_logger is not None and step % args.print_freq == 0:
            log_dict = {
                "psnr": psnr,
                "loss": loss_value_reduced,
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "tokenization": tokenization_time,
                "samples_per_sec_per_gpu": samples_per_second_per_gpu,
                "samples_per_sec": samples_per_second,
            }
            wandb_logger.update(log_dict, step=calib_global_step)

    metric_logger.synchronize_between_processes()
    logger.info(f"Averaged stats: {metric_logger}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_one_epoch_generator(
    args: argparse.Namespace,
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_scaler: misc.NativeScalerWithGradNormCount,
    wandb_logger: WandbLogger | None,
    epoch: int,
    ema_model: torch.nn.Module,
    tokenizer: torch.nn.Module | None = None,
):
    model.train(True)
    metric_file = os.path.join(args.log_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metric_file, prefetch=True)
    metric_logger.add_meter("lr", SmoothedValue(1, "{value:.6f}"))
    metric_logger.add_meter("samples/s/gpu", SmoothedValue(args.print_freq, "{avg:.2f}"))
    steps_per_epoch = len(data_loader)
    header = f"Epoch: [{epoch}]"
    logger.info(f"log dir: {args.log_dir}")
    start_time = time.perf_counter()

    for step, data_dict in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
        # calibrate 1 epoch = 1000 iterations regardless of batch size
        frac_epoch = step / steps_per_epoch + epoch  # fraction of the current epoch
        calib_global_step = int(frac_epoch * 1000)
        tokenization_time = 0.0

        if args.use_cached_tokens:
            # load posterior moments and sample
            moments, labels = data_dict["token"], data_dict["label"]
            x = tokenizer.sample_from_moments(moments)

        elif args.tokenizer is not None:
            # online tokenization
            imgs, labels = data_dict["img"], data_dict["label"]
            # tokenization time estimate is not strictly accurate, but it's a good approximation
            tokenizer_start_time = time.perf_counter()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                x = tokenizer.tokenize(imgs, sampling=True)
            tokenization_time = time.perf_counter() - tokenizer_start_time

        else:
            # pixel-space inputs, good luck : )
            x, labels = data_dict["img"], data_dict["label"]

        misc.adjust_learning_rate(optimizer, frac_epoch, args)

        # forward pass
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(x, labels)
            loss_value = loss.item()

        # backward pass
        grad_norm = loss_scaler(loss, optimizer, args.grad_clip, model.parameters())
        optimizer.zero_grad(set_to_none=True)

        # update ema model
        ema_model.step(model)

        torch.cuda.synchronize()

        # log metrics
        loss_value_reduced = dist.all_reduce_mean(loss_value)
        psnr = -10 * np.log10(loss_value_reduced)
        samples_per_second_per_gpu = args.batch_size * (step + 1) / (time.perf_counter() - start_time)
        samples_per_second = samples_per_second_per_gpu * args.world_size
        metric_logger.update(
            loss=loss_value_reduced,
            psnr=psnr,
            grad_norm=grad_norm,
            lr=optimizer.param_groups[0]["lr"],
            tokenization=tokenization_time,
            **{"samples/s/gpu": samples_per_second_per_gpu, "samples/s": samples_per_second},
        )
        if wandb_logger is not None and step % args.print_freq == 0:
            log_dict = {
                "psnr": psnr,
                "loss": loss_value_reduced,
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "tokenization": tokenization_time,
                "samples_per_sec_per_gpu": samples_per_second_per_gpu,
                "samples_per_sec": samples_per_second,
            }
            wandb_logger.update(log_dict, step=calib_global_step)

    metric_logger.synchronize_between_processes()
    logger.info(f"Averaged stats: {metric_logger}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def train_one_epoch_tokenizer(
    args: argparse.Namespace,
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_scaler: misc.NativeScalerWithGradNormCount,
    wandb_logger: WandbLogger | None,
    epoch: int,
    ema_model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    discriminator_optimizer: torch.optim.Optimizer,
    discriminator_loss_scaler: misc.NativeScalerWithGradNormCount,
):
    model.train(True)
    metric_file = os.path.join(args.log_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metric_file, prefetch=True)
    metric_logger.add_meter("lr", SmoothedValue(1, "{value:.6f}"))
    metric_logger.add_meter("samples/s/gpu", SmoothedValue(args.print_freq, "{avg:.2f}"))
    steps_per_epoch = len(data_loader)
    header = f"Epoch: [{epoch}]"
    logger.info(f"log dir: {args.log_dir}")
    start_time = time.perf_counter()

    for step, data_dict in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
        # calibrate 1 epoch = 1000 iterations regardless of batch size
        frac_epoch = step / steps_per_epoch + epoch  # fraction of the current epoch
        calib_global_step = int(frac_epoch * 1000)
        x = data_dict["img"]

        optimizer.zero_grad(set_to_none=True)
        discriminator_optimizer.zero_grad(set_to_none=True)

        # Adjust learning rates
        misc.adjust_learning_rate(optimizer, frac_epoch, args)
        misc.adjust_learning_rate(discriminator_optimizer, frac_epoch, args, is_discriminator=True)

        # Forward pass and generator loss
        with torch.autocast("cuda", dtype=torch.bfloat16):
            results = model(x)
            reconstructions, posteriors = results
            # Normalize inputs to [0, 1] range for loss function
            targets = x * 0.5 + 0.5
            reconstructions = reconstructions * 0.5 + 0.5
            ae_loss, loss_dict = loss_fn(targets, reconstructions, posteriors, epoch, "generator")

            # Process loss dictionary
            autoencoder_logs = {}
            for k, v in loss_dict.items():
                if k in ["discriminator_factor", "d_weight"]:
                    autoencoder_logs[k] = v.cpu().item() if isinstance(v, Tensor) else v
                else:
                    autoencoder_logs[k] = dist.all_reduce_mean(v)

            loss = ae_loss
            loss_dict.update(autoencoder_logs)

        # backward pass for generator
        grad_norm = loss_scaler(loss, optimizer, args.grad_clip, model.parameters())

        # update ema model
        ema_model.step(model)

        # train discriminator if needed
        discriminator_logs = {}
        if epoch >= args.discriminator_start_epoch:
            # this loss module assumes that both x and reconstructed are in [0, 1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                discriminator_loss, loss_dict_discriminator = loss_fn(
                    targets, reconstructions, posteriors, epoch, mode="discriminator"
                )

            # Gather the losses across all processes for logging
            for k, v in loss_dict_discriminator.items():
                if k in ["logits_real", "logits_fake"]:
                    discriminator_logs[k] = v.cpu().item() if isinstance(v, Tensor) else v
                else:
                    discriminator_logs[k] = dist.all_reduce_mean(v)

            loss_dict.update(discriminator_logs)

            discriminator_grad_norm = discriminator_loss_scaler(
                discriminator_loss,
                discriminator_optimizer,
                args.grad_clip,
                loss_fn.parameters(),
            )
        else:
            discriminator_grad_norm = 0.0

        # Synchronize and log metrics
        torch.cuda.synchronize()
        loss_dict_reduced = {k: dist.all_reduce_mean(v) for k, v in loss_dict.items()}
        loss_dict_reduced.pop("total_loss", None)
        total_loss_reduced = sum(loss for k, loss in loss_dict_reduced.items() if "loss" in k)

        # Update metrics
        samples_per_second_per_gpu = args.batch_size * (step + 1) / (time.perf_counter() - start_time)
        samples_per_second = samples_per_second_per_gpu * args.world_size

        metric_logger.update(
            loss=total_loss_reduced,
            grad_norm=grad_norm,
            discriminator_grad_norm=discriminator_grad_norm,
            lr=optimizer.param_groups[0]["lr"],
            **loss_dict_reduced,
            **{"samples/s/gpu": samples_per_second_per_gpu, "samples/s": samples_per_second},
        )

        # Log to writer
        if wandb_logger is not None and step % args.print_freq == 0:
            log_dict = {
                "loss": total_loss_reduced,
                **loss_dict_reduced,
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "discriminator_grad_norm": discriminator_grad_norm,
                "samples_per_sec_per_gpu": samples_per_second_per_gpu,
                "samples_per_sec": samples_per_second,
            }
            wandb_logger.update(log_dict, step=calib_global_step)

    metric_logger.synchronize_between_processes()
    logger.info(f"Averaged stats: {metric_logger}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


# @torch.compile
def InfoNCE(x1: Tensor, x2: Tensor, ln: bool):
    '''
    x1: (B, L, d)
    x2: (B, L, d)
    '''
    x1, x2 = x1.flatten(1, -1), x2.flatten(1, -1)
    N, D = x1.shape
    l2 = x1.square().mean(dim=-1, keepdim=True) + x2.square().mean(dim=-1) - 2 * ((1/D) * x1) @ x2.T
    if ln:
        sim = -F.layer_norm(l2, (N, ))
    else:
        sim = -l2
    loss = F.cross_entropy(sim, torch.arange(N, device=x1.device))
    return loss


def diffjac(x, x_1_1, x_1_2, alpha, dot_alpha, beta, dot_beta, prob_offset: float=0.5):
    u_t_1 = dot_alpha * x_1_1 + (dot_beta/beta) * (x - alpha*x_1_1)#(B, d)
    u_t_2 = dot_alpha * x_1_2 + (dot_beta/beta) * (x - alpha*x_1_2)#(B, d)
                
    A_t = 1/(beta**2*dot_alpha/alpha - dot_beta/beta) # (B, 1)
    C_t = (dot_beta/beta) # (B, 1)

    estim =  0.5 * u_t_1.unsqueeze(-1) * u_t_1.unsqueeze(-2)
    estim += 0.5 * u_t_2.unsqueeze(-1) * u_t_2.unsqueeze(-2)
    estim -= 0.5 * u_t_1.unsqueeze(-1) * u_t_2.unsqueeze(-2)
    estim -= 0.5 * u_t_2.unsqueeze(-1) * u_t_1.unsqueeze(-2) # (B, d, d)
    estim = A_t.unsqueeze(-1) * estim # (B, d, d)
    estim = estim + C_t.unsqueeze(-1) * torch.eye(x_1_1.shape[1], dtype=x_1_1.dtype, device=x_1_1.device)# (B, d, d)

    p_t_1 = torch.exp(prob_offset-0.5 * torch.square((x-alpha*x_1_1)/beta).mean(dim=1)) #(B,)
    p_t_2 = torch.exp(prob_offset-0.5 * torch.square((x-alpha*x_1_2)/beta).mean(dim=1)) #(B,)
    estim = estim * (p_t_1 * p_t_2).reshape(-1, 1, 1) # (B, d, d)
    return estim


def diffcov(x, x_1_1, x_1_2, alpha, dot_alpha, beta, dot_beta, prob_offset: float=0.5, prob_coeff: float=1.):
    u_t_1 = dot_alpha * x_1_1 + (dot_beta/beta) * (x - alpha*x_1_1)#(B, d)
    u_t_2 = dot_alpha * x_1_2 + (dot_beta/beta) * (x - alpha*x_1_2)#(B, d)
    estim =  0.5 * u_t_1.unsqueeze(-1) * u_t_1.unsqueeze(-2)
    estim += 0.5 * u_t_2.unsqueeze(-1) * u_t_2.unsqueeze(-2)
    estim -= 0.5 * u_t_1.unsqueeze(-1) * u_t_2.unsqueeze(-2)
    estim -= 0.5 * u_t_2.unsqueeze(-1) * u_t_1.unsqueeze(-2) # (B, d, d)
    p_t_1 = torch.exp(prob_offset-0.5 * prob_coeff * torch.square((x-alpha*x_1_1)/beta).mean(dim=1)) #(B,)
    p_t_2 = torch.exp(prob_offset-0.5 * prob_coeff * torch.square((x-alpha*x_1_2)/beta).mean(dim=1)) #(B,)
    estim = estim * (p_t_1 * p_t_2).reshape(-1, 1, 1) # (B, d, d)
    return estim



@torch.compile
def byolloss(x1: Tensor, unbiased=True):
    '''
    x1 (B, L, d)
    '''
    x1 = x1.flatten(1, -1) # (B, d)
    if unbiased:
        x1, x2 = x1.chunk(2, 0) # (B', d), (B', d)
        x1mean, x2mean = x1.mean(dim=0), x2.mean(dim=0)
        # x1var, x2var = x1.square().mean(dim=0), x2.square().mean(dim=0)
        x1 = x1/(1e-5 + x1.shape[0] ** 0.5)
        x2 = x2/(1e-5 + x2.shape[0] ** 0.5)
        cov1 = x1.T @ x1 # (d, d)
        cov2 = x2.T @ x2 # (d, d)
        
        varloss = (torch.diag(cov1) - 1) * (torch.diag(cov2) - 1)
        corloss = cov1 * cov2
        torch.diagonal(corloss, 0, -1, -2)[:] = 0
        return varloss.mean(), corloss.mean(), (x1mean * x2mean).mean()
    else:
        xmean = x1.mean(dim=0)
        xvar = x1.square().mean(dim=0)
        x1 = x1 / (x1.shape[0]**0.5)
        xcov = x1.T @ x1
        torch.diagonal(xcov, 0, -1, -2)[:] = 0
    return (xvar-1).square().mean(), xcov.square().mean(), xmean.square().mean()
    

@torch.compile
def probloss(x1: Tensor, alpha: Tensor):
    '''
    x1 (B, L, d)
    '''
    x1 = x1.flatten(1, -1).float() # (B, d)
    D = x1.shape[1]
    alpha = alpha.reshape(-1).float() # (B)
    dist = torch.cdist(x1, x1) # (B, B)
    gaussianlogit = - (alpha/2).reshape(-1, 1) * (alpha/2).reshape(1, -1) * dist.square()
    return torch.mean(torch.exp(gaussianlogit))

@torch.compile
def probloss(x1: Tensor, alpha: Tensor):
    '''
    x1 (B, L, d)
    '''
    x1 = x1.flatten(1, -1).float() # (B, d)
    D = x1.shape[1]
    alpha = alpha.reshape(-1).float() # (B)
    dist = torch.cdist(x1, x1) # (B, B)
    gaussianlogit = - (alpha/2).reshape(-1, 1) * (alpha/2).reshape(1, -1) * dist.square()
    return torch.mean(torch.exp(gaussianlogit))


@torch.compile
def prob_int_loss(x1: Tensor, upperalpha: float=0.01):
    '''
    x1 (B, L, d)
    '''
    x1 = x1.flatten(1, -1).float() # (B, d)
    x1 = x1 * (1/64)
    upperalpha = upperalpha * 64
    dist = torch.cdist(x1, x1, p=2) # (B, B)
    B = dist.shape[0]
    dist = dist.flatten()[1:].reshape(B-1, B+1)[:,:-1].flatten() # get non-diag elements
    return torch.mean(torch.erf(upperalpha/2 * dist)/(dist+1e-4))

@torch.compile
def covloss(x: Tensor, x1: Tensor, alpha: Tensor, dot_alpha: Tensor, beta: Tensor, dot_beta: Tensor, prob_offset: float=0.5):
    '''
    x (B, L, d)
    x1 (B, L, d)
    alpha (B, 1, 1)
    '''
    x = x.flatten(1, -1) #(B, d)
    x1 = x1.flatten(1, -1) #(B, d)
    alpha = alpha.flatten(1, -1) #(B, 1)
    dot_alpha = dot_alpha.flatten(1, -1) #(B, 1)
    beta = beta.flatten(1, -1) #(B, 1)
    dot_beta = dot_beta.flatten(1, -1) #(B, 1)
    cov1 = diffcov(x, x1.roll(shifts=[1], dims=[0]), x1.roll(shifts=[2], dims=[0]), alpha, dot_alpha, beta, dot_beta, prob_offset)
    cov2 = diffcov(x, x1.roll(shifts=[3], dims=[0]), x1.roll(shifts=[4], dims=[0]), alpha, dot_alpha, beta, dot_beta, prob_offset)

    uvar = torch.diagonal(cov1, dim1=-1, dim2=-2) * torch.diagonal(cov2, dim1=-1, dim2=-2)

    
    covsq: torch.Tensor = cov1 * cov2    
    corsq = covsq.clone()
    torch.diagonal(corsq, dim1=-1, dim2=-2)[:] = 0
    
    return uvar.mean(), corsq.mean()


@torch.compile
def jacloss(x: Tensor, x1: Tensor, alpha: Tensor, dot_alpha: Tensor, beta: Tensor, dot_beta: Tensor, prob_offset: float=0.5):
    '''
    x (B, L, d)
    x1 (B, L, d)
    alpha (B, 1, 1)
    '''
    x = x.flatten(1, -1) #(B, d)
    x1 = x1.flatten(1, -1) #(B, d)
    alpha = alpha.flatten(1, -1) #(B, 1)
    dot_alpha = dot_alpha.flatten(1, -1) #(B, 1)
    beta = beta.flatten(1, -1) #(B, 1)
    dot_beta = dot_beta.flatten(1, -1) #(B, 1)
    j1 = 10 * diffjac(x, x1.roll(shifts=[1], dims=[0]), x1.roll(shifts=[2], dims=[0]), alpha, dot_alpha, beta, dot_beta, prob_offset)
    j2 = 10 * diffjac(x, x1.roll(shifts=[3], dims=[0]), x1.roll(shifts=[4], dims=[0]), alpha, dot_alpha, beta, dot_beta, prob_offset)
    return (j1 * j2).mean(dim=(1, 2))

@torch.compile
def lyaloss(x: Tensor, x1: Tensor, alpha: Tensor, dot_alpha: Tensor, beta: Tensor, dot_beta: Tensor, prob_offset: float=0.5):
    '''
    x (B, L, d)
    x1 (B, L, d)
    alpha (B, 1, 1)
    '''
    x = x.flatten(1, -1) #(B, d)
    x1 = x1.flatten(1, -1) #(B, d)
    alpha = alpha.flatten(1, -1) #(B, 1)
    dot_alpha = dot_alpha.flatten(1, -1) #(B, 1)
    beta = beta.flatten(1, -1) #(B, 1)
    dot_beta = dot_beta.flatten(1, -1) #(B, 1)
    j1 = diffjac(x, x1.roll(shifts=[1], dims=[0]), x1.roll(shifts=[2], dims=[0]), alpha, dot_alpha, beta, dot_beta, prob_offset)
    j2 = diffjac(x, x1.roll(shifts=[3], dims=[0]), x1.roll(shifts=[4], dims=[0]), alpha, dot_alpha, beta, dot_beta, prob_offset)
    jsq = 10 * (j1 * j2)
    torch.diagonal(jsq, dim1=1, dim2=2)[:] = 0
    trloss = torch.diagonal(j1, dim1=1, dim2=2).mean() + torch.diagonal(j2, dim1=1, dim2=2).mean()
    return jsq.mean(dim=(1, 2)), 0.5 * trloss


@torch.compile
def divloss(x: Tensor, x1: Tensor, alpha: Tensor, dot_alpha: Tensor, beta: Tensor, dot_beta: Tensor):
    '''
    x (B, L, d)
    x1 (B, L, d)
    alpha (B, 1, 1)
    '''
    x = x.flatten(1, -1) #(B, d)
    x1 = x1.flatten(1, -1) #(B, d)
    alpha = alpha.flatten(1, -1) #(B, 1)
    dot_alpha = dot_alpha.flatten(1, -1) #(B, 1)
    beta = beta.flatten(1, -1) #(B, 1)
    dot_beta = dot_beta.flatten(1, -1) #(B, 1)
     
    x_1_1 = x1.roll(shifts=[1], dims=[0])
    x_1_2 = x1.roll(shifts=[2], dims=[0])
    
    u_t_1 = dot_alpha * x_1_1 + (dot_beta/beta) * (x - alpha*x_1_1)#(B, d)
    u_t_2 = dot_alpha * x_1_2 + (dot_beta/beta) * (x - alpha*x_1_2)#(B, d)
                
    A_t = 1/(beta**2*dot_alpha/alpha - dot_beta/beta) # (B, 1)
    C_t = (dot_beta/beta) # (B, 1)
    
    estim =  0.5 * u_t_1.square() + 0.5 * u_t_2.square() - u_t_1 * u_t_2 # (B, d)
    estim = A_t * estim # (B, d)
    estim = estim + C_t # (B, d)

    p_t_1 = torch.exp(-0.5 * torch.square((x-alpha*x_1_1)/beta))  # (B, d)
    p_t_2 = torch.exp(-0.5 * torch.square((x-alpha*x_1_2)/beta))
    estim = estim * p_t_1 * p_t_2 # (B, d)
    return estim.square().mean(dim=(1))

class DistributedSimCov:
    def __init__(self, gather_grad=True):
        super().__init__()
        self.gather_grad = gather_grad
        self.world_size = torch.distributed.get_world_size()
        self.rank = torch.distributed.get_rank()
        #assert (torch.distributed.is_initialized() and torch.distributed.get_world_size() > 1)
        
    @torch.compile
    def forward(self, z: torch.Tensor, alpha_t: torch.Tensor, max_alpha: float=0.5, except_self: bool=False, norm_coeff: float=0.1):
        """
        Compute contrastive loss across all GPUs
        Args:
        """
        norm_coeff = norm_coeff / max_alpha

        z = z.flatten(1, -1) * (1/2)
        z = z.float()
        alpha_t = alpha_t.reshape(-1, 1).float()
        z_all, startlen, endlen = self._gather_embeddings(z)
        # Compute similarity matrices
        
        nz = norm_coeff * max_alpha * z
        nz_all = norm_coeff * max_alpha * z_all 
        distsq = nz.square().sum(dim=-1).unsqueeze(-1) + nz_all.square().sum(dim=-1) -  2 * nz @ nz_all.T
        distsq = ((1/norm_coeff)**2) * distsq 
        
        logits = - (alpha_t.square() * distsq)
        if except_self:
            torch.diagonal(logits[:, startlen:endlen])[:] = torch.finfo(logits.dtype).min
        prob = torch.softmax(logits, dim=-1)

        sqmean = prob @ z_all.square()
        mean = prob @ z_all
        diff = sqmean - mean.square()
        return (2 ** 2) * diff.mean()
    
    def _gather_embeddings(self, embeddings):
        """Gather embeddings from all GPUs"""
        if self.world_size == 1:
            return embeddings
            
        # Gather all embeddings
        embeddings_list = [torch.zeros_like(embeddings) for _ in range(self.world_size)]
        torch.distributed.all_gather(embeddings_list, embeddings)
        
        # Remove gradients if not needed
        if not self.gather_grad:
            embeddings_list = [emb.detach() for emb in embeddings_list]

        lens = [emb.shape[0] for emb in embeddings_list]
        startlen = sum(lens[:self.rank])
        endlen = sum(lens[:self.rank+1])

        return torch.cat(embeddings_list, dim=0), startlen, endlen
    

class DistributedMocoCov:
    def __init__(self, device, batch_size, num_buffer, dim):
        super().__init__()
        self.world_size = torch.distributed.get_world_size()
        self.rank = torch.distributed.get_rank()
        self.total_batch_size = self.world_size * batch_size
        self.buffer_size = self.total_batch_size * num_buffer
        self.queue = torch.zeros(self.buffer_size, dim, device=device, dtype=torch.float)
        self.queue_ptr = 0

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """将 keys 入队，最老的出队"""
        batch_size = keys.shape[0]
        assert batch_size == self.total_batch_size
        self.queue[self.queue_ptr:self.queue_ptr + batch_size] = keys.detach()
        self.queue_ptr = (self.queue_ptr + batch_size) % self.buffer_size

    @torch.compile
    def forward(self, z: torch.Tensor, alpha_t: torch.Tensor, max_alpha: float=0.5, except_self: bool=False, norm_coeff: float=0.1, z_j: torch.Tensor=None):
        """
        Compute contrastive loss across all GPUs
        Args:
        """
        norm_coeff = norm_coeff / max_alpha
        alpha_t = alpha_t.reshape(-1, 1).float()

        z = z.flatten(1, -1) * (1/2)
        z = z.float()
        if z_j is None:
            z_all, startlen, endlen = self._gather_embeddings(z)
        else:
            z_j = z_j.flatten(1, -1) * (1/2)
            z_j = z_j.float()
            z_all, startlen, endlen = self._gather_embeddings(z_j)
        z_neg = torch.concat((z_all, self.queue), dim=0)
        # Compute similarity matrices
        
        nz = norm_coeff * max_alpha * z
        nz_neg = norm_coeff * max_alpha * z_neg 
        distsq = nz.square().sum(dim=-1).unsqueeze(-1) + nz_neg.square().sum(dim=-1) -  2 * nz @ nz_neg.T
        distsq = ((1/norm_coeff)**2) * distsq 
        
        logits = - (alpha_t.square() * distsq)
        if except_self:
            torch.diagonal(logits[:, startlen:endlen])[:] = torch.finfo(logits.dtype).min
        prob = torch.softmax(logits, dim=-1)

        sqmean = prob @ z_neg.square()
        mean = prob @ z_neg
        diff = sqmean - mean.square()

        self._dequeue_and_enqueue(z_all)

        return (2 ** 2) * diff.mean()
    
    @torch.no_grad()
    def _gather_embeddings(self, embeddings):
        """Gather embeddings from all GPUs"""
        if self.world_size == 1:
            return embeddings.detach(), 0, embeddings.shape[0]
            
        # Gather all embeddings
        embeddings_list = [torch.zeros_like(embeddings) for _ in range(self.world_size)]
        torch.distributed.all_gather(embeddings_list, embeddings.detach())
        embeddings_list = [emb.detach() for emb in embeddings_list]
        lens = [emb.shape[0] for emb in embeddings_list]
        startlen = sum(lens[:self.rank])
        endlen = sum(lens[:self.rank+1])

        return torch.cat(embeddings_list, dim=0), startlen, endlen


class DistributedAccumulateCov:
    def __init__(self, device, batch_size, num_buffer, dim):
        super().__init__()
        self.world_size = torch.distributed.get_world_size()
        self.rank = torch.distributed.get_rank()
        self.total_batch_size = self.world_size * batch_size
        self.buffer_size = self.total_batch_size * num_buffer
        self.queue = torch.zeros(self.buffer_size, dim, device=device, dtype=torch.float)
        self.queue_ptr = 0

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys):
        """将 keys 入队，最老的出队"""
        batch_size = keys.shape[0]
        assert batch_size == self.total_batch_size
        self.queue[self.queue_ptr:self.queue_ptr + batch_size] = keys.detach()
        self.queue_ptr = (self.queue_ptr + batch_size) % self.buffer_size

    @torch.compile
    def forward(self, z: torch.Tensor, alpha_t: torch.Tensor, d_t: torch.Tensor, max_alpha: float=1.0, except_self: bool=False, norm_coeff: float=0.1, z_j: torch.Tensor=None):
        """
        Compute contrastive loss across all GPUs
        Args:
        """
        norm_coeff = norm_coeff / max_alpha
        alpha_t = alpha_t.reshape(-1, 1).float()

        z = z.flatten(1, -1) * (1/2)
        z = z.float()
        if z_j is None:
            z_all, startlen, endlen = self._gather_embeddings(z)
        else:
            z_j = z_j.flatten(1, -1) * (1/2)
            z_j = z_j.float()
            z_all, startlen, endlen = self._gather_embeddings(z_j)

        z_all_len = z_all.shape[0]
        z_neg = torch.concat((z_all, self.queue), dim=0)
        
        # Compute similarity matrices
        nz = norm_coeff * max_alpha * z
        nz_neg = norm_coeff * max_alpha * z_neg
        distsq = nz.square().sum(dim=-1).unsqueeze(-1) + nz_neg.square().sum(dim=-1) -  2 * nz @ nz_neg.T
        distsq = ((1/norm_coeff)**2) * distsq 
        
        logits = - (alpha_t.square() * distsq)
        if except_self:
            torch.diagonal(logits[:, startlen:endlen])[:] = torch.finfo(logits.dtype).min
        
        prob = torch.softmax(logits[:, :z_all_len], dim=-1)
        sqmean = (d_t.square().reshape(-1, 1) * prob) @ z_all.square()
        mean = (d_t.reshape(-1, 1) * prob) @ z_all
        diff = sqmean - mean.square() # (B, D)
        diff = diff.mean(dim=-1) # (B,)

        weight = (z_neg.shape[0]/z_all_len) * torch.exp(torch.logsumexp(logits[:, :z_all_len], dim=-1) - torch.logsumexp(logits, dim=-1)).detach() # (B, )
        weight.clamp_max_(5)

        diff = diff * weight

        self._dequeue_and_enqueue(z_all)
        return (2 ** 2) * diff.mean()
    
    def _gather_embeddings(self, embeddings):
        """Gather embeddings from all GPUs"""
        if self.world_size == 1:
            return embeddings, 0, embeddings.shape[0]
        
        # Gather all embeddings
        embeddings_list = [torch.zeros_like(embeddings) for _ in range(self.world_size)]
        torch.distributed.all_gather(embeddings_list, embeddings)
        embeddings_list = [emb for emb in embeddings_list]
        lens = [emb.shape[0] for emb in embeddings_list]
        startlen = sum(lens[:self.rank])
        endlen = sum(lens[:self.rank+1])

        return torch.cat(embeddings_list, dim=0), startlen, endlen


class LabelMoco:
    def __init__(self, device, batch_size, num_buffer, dim, norm_coeff: float=0.1):
        super().__init__()
        self.world_size = torch.distributed.get_world_size()
        self.rank = torch.distributed.get_rank()
        self.total_batch_size = self.world_size * batch_size
        self.buffer_size = self.total_batch_size * num_buffer
        self.queue = torch.zeros((self.buffer_size, dim), device=device, dtype=torch.float)
        self.labelqueue = torch.zeros((self.buffer_size, ), device=device, dtype=torch.int) - 1
        self.queue_ptr = 0
        self.norm_coeff = norm_coeff

    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys, labels):
        """将 keys 入队，最老的出队"""
        batch_size = keys.shape[0]
        assert batch_size == self.total_batch_size
        self.queue[self.queue_ptr:self.queue_ptr + batch_size] = keys.detach()
        self.labelqueue[self.queue_ptr:self.queue_ptr + batch_size] = labels.detach()
        self.queue_ptr = (self.queue_ptr + batch_size) % self.buffer_size

    @torch.compile
    def forward(self, z: torch.Tensor, labels: torch.IntTensor, z_j: torch.Tensor=None, except_self: bool=True):
        """
        Compute contrastive loss across all GPUs
        Args:
        """
        z = z.flatten(1, -1) * self.norm_coeff
        z = z.float()
        labels = labels.flatten().int()
        if z_j is None:
            z_all, label_all, startlen, endlen = self._gather_embeddings(z, labels)
        else:
            z_j = z_j.flatten(1, -1) * self.norm_coeff
            z_j = z_j.float()
            z_all, label_all, startlen, endlen = self._gather_embeddings(z_j, labels)
        
        z_neg = torch.concat((z_all, self.queue), dim=0)
        label_neg = torch.concat((label_all, self.labelqueue), dim=0)

        distsq = z.square().sum(dim=-1).unsqueeze(-1) + z_neg.square().sum(dim=-1) -  2 * z @ z_neg.T
        distsq = distsq - distsq.detach().mean(dim=-1, keepdim=True)
        logits = - distsq
        
        pos_mask = labels.reshape(-1, 1) == label_neg
        
        if except_self:
            torch.diagonal(logits[:, startlen:endlen])[:] = torch.finfo(logits.dtype).min
            torch.diagonal(pos_mask[:, startlen:endlen])[:] = 0

        neg_logits = logits.clone()
        neg_logits = neg_logits.masked_fill_(pos_mask, torch.finfo(logits.dtype).min)
        neg_loss = torch.logsumexp(neg_logits, dim=-1)
        row_weight = pos_mask.float().sum(dim=-1)
        row_weight = row_weight / row_weight.sum()
        neg_loss = torch.inner(neg_loss, row_weight)
        pos_loss = - logits[pos_mask].mean()
        self._dequeue_and_enqueue(z_all, label_all)
        return pos_loss, neg_loss
    
    @torch.compile
    def disp_forward(self, z: torch.Tensor, labels: torch.IntTensor, z_j: torch.Tensor=None, except_self: bool=True):
        """
        Compute contrastive loss across all GPUs
        Args:
        """
        z = z.flatten(1, -1) * self.norm_coeff
        z = z.float()
        labels = labels.flatten().int()
        if z_j is None:
            z_all, label_all, startlen, endlen = self._gather_embeddings(z, labels)
        else:
            z_j = z_j.flatten(1, -1) * self.norm_coeff
            z_j = z_j.float()
            z_all, label_all, startlen, endlen = self._gather_embeddings(z_j, labels)
        
        z_neg = torch.concat((z_all, self.queue), dim=0)
        label_neg = torch.concat((label_all, self.labelqueue), dim=0)

        distsq = z.square().sum(dim=-1).unsqueeze(-1) + z_neg.square().sum(dim=-1) -  2 * z @ z_neg.T
        logits = - distsq
        
        pos_mask = labels.reshape(-1, 1) == label_neg
        
        if except_self:
            torch.diagonal(logits[:, startlen:endlen])[:] = torch.finfo(logits.dtype).min
            torch.diagonal(pos_mask[:, startlen:endlen])[:] = 0

        pos_loss = - logits[pos_mask].mean()
        
        disp_logits = z.square().sum(dim=-1).unsqueeze(-1) + z.square().sum(dim=-1) -  2 * z @ z.T
        disp_logits = disp_logits.clamp_max_(4*z.shape[1] * (self.norm_coeff**2))
        disp_logits = - disp_logits
        torch.diagonal(disp_logits)[:] = torch.finfo(disp_logits.dtype).min
        disp_logits = disp_logits.masked_fill_(labels==labels.unsqueeze(-1), torch.finfo(disp_logits.dtype).min)
        disp_loss = torch.logsumexp(disp_logits, dim=-1).mean()
        self._dequeue_and_enqueue(z_all, label_all)
        return pos_loss, disp_loss
    
    @torch.no_grad()
    def _gather_embeddings(self, embeddings, labels):
        """Gather embeddings from all GPUs"""
        if self.world_size == 1:
            return embeddings.detach(), labels, 0, embeddings.shape[0]
            
        # Gather all embeddings
        embeddings_list = [torch.zeros_like(embeddings) for _ in range(self.world_size)]
        torch.distributed.all_gather(embeddings_list, embeddings.detach())
        embeddings_list = [emb.detach() for emb in embeddings_list]
        lens = [emb.shape[0] for emb in embeddings_list]
        startlen = sum(lens[:self.rank])
        endlen = sum(lens[:self.rank+1])

        labels_list = [torch.zeros_like(labels) for _ in range(self.world_size)]
        torch.distributed.all_gather(labels_list, labels.detach())
        labels_list = [emb.detach() for emb in labels_list]

        return torch.cat(embeddings_list, dim=0), torch.concat(labels_list, dim=0), startlen, endlen


class LabeledAccCov:
    def __init__(self, device, batch_size, num_buffer, dim):
        super().__init__()
        self.world_size = torch.distributed.get_world_size()
        self.rank = torch.distributed.get_rank()
        self.total_batch_size = self.world_size * batch_size
        self.buffer_size = self.total_batch_size * num_buffer
        self.queue = torch.zeros(self.buffer_size, dim, device=device, dtype=torch.float)
        self.labelqueue = torch.zeros((self.buffer_size, ), device=device, dtype=torch.int) - 1
        self.queue_ptr = 0
        
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys, labels):
        """将 keys 入队，最老的出队"""
        batch_size = keys.shape[0]
        assert batch_size == self.total_batch_size
        self.queue[self.queue_ptr:self.queue_ptr + batch_size] = keys.detach()
        self.labelqueue[self.queue_ptr:self.queue_ptr + batch_size] = labels.detach()
        self.queue_ptr = (self.queue_ptr + batch_size) % self.buffer_size
    
    @torch.compile
    def forward(self, z: torch.Tensor, labels: torch.Tensor, alpha_t: torch.Tensor, d_t: torch.Tensor, max_alpha: float=1.0, except_self: bool=False, norm_coeff: float=0.1, z_j: torch.Tensor=None):
        """
        Compute contrastive loss across all GPUs
        Args:
        """
        norm_coeff = norm_coeff / max_alpha
        alpha_t = alpha_t.reshape(-1, 1).float()

        labels = labels.flatten().int()

        z = z.flatten(1, -1) * (1/2)
        z = z.float()
        if z_j is None:
            z_all, label_all, startlen, endlen = self._gather_embeddings(z, labels)
        else:
            z_j = z_j.flatten(1, -1) * (1/2)
            z_j = z_j.float()
            z_all, label_all, startlen, endlen = self._gather_embeddings(z_j, labels)

        z_all_len = z_all.shape[0]
        z_neg = torch.concat((z_all, self.queue), dim=0)
        
        label_neg = torch.concat((label_all, self.labelqueue), dim=0)

        pos_mask = labels.unsqueeze(-1) == label_neg

        # Compute similarity matrices
        nz = norm_coeff * max_alpha * z
        nz_neg = norm_coeff * max_alpha * z_neg
        distsq = nz.square().sum(dim=-1).unsqueeze(-1) + nz_neg.square().sum(dim=-1) -  2 * nz @ nz_neg.T
        distsq = ((1/norm_coeff)**2) * distsq 
        
        logits = - (alpha_t.square() * distsq)
        if except_self:
            torch.diagonal(logits[:, startlen:endlen])[:] = torch.finfo(logits.dtype).min
            torch.diagonal(pos_mask[:, startlen:endlen])[:] = 0
            logits = logits.masked_fill_(pos_mask.logical_not(), torch.finfo(logits.dtype).min)
            logits = logits[pos_mask.any(dim=-1)]
            d_t = d_t[pos_mask.any(dim=-1)]
        
        prob = torch.softmax(logits[:, :z_all_len], dim=-1)
        sqmean = (d_t.square().reshape(-1, 1) * prob) @ z_all.square()
        mean = (d_t.reshape(-1, 1) * prob) @ z_all
        diff = sqmean - mean.square() # (B, D)
        diff = diff.mean(dim=-1) # (B,)

        weight = (z_neg.shape[0]/z_all_len) * torch.exp(torch.logsumexp(logits[:, :z_all_len], dim=-1) - torch.logsumexp(logits, dim=-1)).detach() # (B, )
        weight.clamp_max_(5)

        diff = diff * weight

        self._dequeue_and_enqueue(z_all, label_all)
        return (2 ** 2) * diff.mean()
    
    def _gather_embeddings(self, embeddings, labels):
        """Gather embeddings from all GPUs"""
        if self.world_size == 1:
            return embeddings, labels, 0, embeddings.shape[0]
        
        # Gather all embeddings
        embeddings_list = [torch.zeros_like(embeddings) for _ in range(self.world_size)]
        torch.distributed.all_gather(embeddings_list, embeddings)
        embeddings_list = [emb for emb in embeddings_list]
        lens = [emb.shape[0] for emb in embeddings_list]
        startlen = sum(lens[:self.rank])
        endlen = sum(lens[:self.rank+1])

        labels_list = [torch.zeros_like(labels) for _ in range(self.world_size)]
        torch.distributed.all_gather(labels_list, labels)
        labels_list = [emb for emb in labels_list]

        return torch.cat(embeddings_list, dim=0), torch.cat(labels_list, dim=0), startlen, endlen

GLOBAL_TRAIN_STEP = 0
GLOBAL_MOCOCOV = None
def train_one_epoch_tokenizer_contrast(
    args: argparse.Namespace,
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_scaler: misc.NativeScalerWithGradNormCount,
    wandb_logger: WandbLogger | None,
    epoch: int,
    ema_model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    discriminator_optimizer: torch.optim.Optimizer,
    discriminator_loss_scaler: misc.NativeScalerWithGradNormCount,
):
    #torch.autograd.set_detect_anomaly(True)
    #torch._dynamo.config.disable = True
    torch.cuda.empty_cache()
    global GLOBAL_TRAIN_STEP
    global GLOBAL_MOCOCOV
    cons_type: str = args.cons_type
    model.train(True)
    metric_file = os.path.join(args.log_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metric_file, prefetch=True)
    metric_logger.add_meter("lr", SmoothedValue(1, "{value:.6f}"))
    metric_logger.add_meter("samples/s/gpu", SmoothedValue(args.print_freq, "{avg:.2f}"))
    steps_per_epoch = len(data_loader)
    header = f"Epoch: [{epoch}]"
    logger.info(f"log dir: {args.log_dir}")
    start_time = time.perf_counter()

    simcov = DistributedSimCov()
    ema_model.eval()

    for step, data_dict in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
        # calibrate 1 epoch = 1000 iterations regardless of batch size
        frac_epoch = step / steps_per_epoch + epoch  # fraction of the current epoch
        calib_global_step = int(frac_epoch * 1000)
        x = data_dict["img"]

        x_aug = data_dict["img_aug"]

        optimizer.zero_grad(set_to_none=True)
        discriminator_optimizer.zero_grad(set_to_none=True)

        # Adjust learning rates
        misc.adjust_learning_rate(optimizer, frac_epoch, args)
        misc.adjust_learning_rate(discriminator_optimizer, frac_epoch, args, is_discriminator=True)

        # Forward pass and generator loss
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.use_aug:
                results = model(x, x_aug=x_aug)
            else:
                if cons_type.startswith("emamococov") or cons_type.startswith("lmoco") or cons_type.startswith("ldisp"):
                    with torch.no_grad():
                        z_j = model(x)[1].sample()
                results = model(x, checkpoint=True)
            reconstructions, posteriors = results
            if args.use_aug:
                posteriors, aug_posteriors = posteriors.chunk()
            # Normalize inputs to [0, 1] range for loss function
            targets = x * 0.5 + 0.5
            reconstructions = reconstructions * 0.5 + 0.5
            loss_dict = {}

            x1: torch.Tensor = posteriors.sample()
            if args.use_aug:
                x2: torch.Tensor = aug_posteriors.sample()
                        
            t = torch.rand((x1.shape[0], 1, 1), device=x1.device, dtype=x1.dtype)
            t = 0.01 + (args.max_alpha - 0.01) * t # [0.01, 0.98] to avoid unstablility
            if False:
                # cosine path
                beta_t = torch.cos(0.5*torch.pi * t)
                dot_beta = -0.5*torch.pi*torch.sin(0.5*torch.pi * t)
                alpha_t = torch.sin(0.5*torch.pi * t)
                dot_alpha = 0.5*torch.pi * torch.cos(0.5*torch.pi * t)
            else:
                beta_t = 1 - t
                dot_beta = torch.zeros_like(t)-1
                alpha_t = t
                dot_alpha = torch.zeros_like(t)+1

            
            if cons_type == "x0x1":
                x0 = beta_t * torch.randn_like(x1) + alpha_t * x1
                loss_dict["contrast_loss"] = InfoNCE(x0, x1, not args.no_ln_contrast)
            elif cons_type == "x0x2":
                x0 = beta_t * torch.randn_like(x1) + alpha_t * x1
                loss_dict["contrast_loss"] = InfoNCE(x0, x2, not args.no_ln_contrast)
            elif cons_type == "x1x2":
                x0 = beta_t * torch.randn_like(x1) + alpha_t * x1
                loss_dict["contrast_loss"] = InfoNCE(x1, x2, not args.no_ln_contrast)
            elif cons_type == "div":
                x0 = beta_t * torch.randn_like(x1) + alpha_t * x1
                loss_dict["contrast_loss"] = divloss(x0, x1, alpha_t, dot_alpha, beta_t, dot_beta).mean(dim=0)
            elif cons_type == "prob":
                loss_dict["contrast_loss"] = prob_int_loss(x1, 0.1).mean()
            elif cons_type in ["cov", "covbyol", "byol"]:
                loss_dict["stdloss"], loss_dict["corloss"], loss_dict["meanloss"] = byolloss(x1, unbiased=True)
                loss_dict["ustdloss"], loss_dict["ucorloss"] = covloss(x0, x1, alpha_t, dot_alpha, beta_t, dot_beta)
                if cons_type == "cov":
                    loss_dict["contrast_loss"] = loss_dict["ustdloss"] + loss_dict["ucorloss"]
                elif cons_type == "byol":
                    loss_dict["contrast_loss"] = loss_dict["stdloss"] + loss_dict["corloss"] + loss_dict["meanloss"] 
                elif cons_type == "covbyol":
                    loss_dict["contrast_loss"] = loss_dict["ustdloss"] + loss_dict["ucorloss"] + loss_dict["stdloss"] + loss_dict["corloss"] + loss_dict["meanloss"] 
            elif cons_type.startswith("simcov"):
                loss_dict["contrast_loss"] = simcov.forward(x1, alpha_t, float(cons_type[len("simcov"):]), True, norm_coeff=0.1)
            elif cons_type.startswith("mococov"):
                if GLOBAL_MOCOCOV is None:
                    GLOBAL_MOCOCOV = DistributedMocoCov(x1.device, x1.shape[0], args.contrast_buffer, x1.flatten(1, -1).shape[1])
                loss_dict["contrast_loss"] = GLOBAL_MOCOCOV.forward(x1, alpha_t, float(cons_type[len("mococov"):]), True, norm_coeff=0.1)
            elif cons_type.startswith("emamococov"):
                if GLOBAL_MOCOCOV is None:
                    GLOBAL_MOCOCOV = DistributedMocoCov(x1.device, x1.shape[0], args.contrast_buffer, x1.flatten(1, -1).shape[1])
                loss_dict["contrast_loss"] = GLOBAL_MOCOCOV.forward(x1, alpha_t, float(cons_type[len("emamococov"):]), True, norm_coeff=0.1, z_j=z_j)
            elif cons_type == "acccov":
                if GLOBAL_MOCOCOV is None:
                    GLOBAL_MOCOCOV = DistributedAccumulateCov(x1.device, x1.shape[0], args.contrast_buffer, x1.flatten(1, -1).shape[1])
                D_t = dot_alpha - dot_beta/beta_t * alpha_t
                loss_dict["contrast_loss"] = GLOBAL_MOCOCOV.forward(x1, alpha_t, D_t, 1., True, norm_coeff=0.1)
            elif cons_type == "lacccov":
                if GLOBAL_MOCOCOV is None:
                    GLOBAL_MOCOCOV = LabeledAccCov(x1.device, x1.shape[0], args.contrast_buffer, x1.flatten(1, -1).shape[1])
                D_t = dot_alpha - dot_beta/beta_t * alpha_t
                loss_dict["contrast_loss"] = GLOBAL_MOCOCOV.forward(x1, data_dict["label"], alpha_t, D_t, 1., True, norm_coeff=0.1)
            
            elif cons_type.startswith("lmoco"):
                if GLOBAL_MOCOCOV is None:
                    GLOBAL_MOCOCOV = LabelMoco(x1.device, x1.shape[0], args.contrast_buffer, x1.flatten(1, -1).shape[1], float(cons_type[len("lmoco"):]))
                loss_dict["contrast_posloss"], loss_dict["contrast_negloss"] = GLOBAL_MOCOCOV.forward(x1, data_dict["label"], z_j, except_self=True)
                loss_dict["contrast_loss"] = loss_dict["contrast_posloss"] + loss_dict["contrast_negloss"]
            elif cons_type.startswith("ldisp"):
                if GLOBAL_MOCOCOV is None:
                    GLOBAL_MOCOCOV = LabelMoco(x1.device, x1.shape[0], args.contrast_buffer, x1.flatten(1, -1).shape[1], float(cons_type[len("ldisp"):]))
                loss_dict["contrast_posloss"], loss_dict["contrast_negloss"] = GLOBAL_MOCOCOV.disp_forward(x1, data_dict["label"], z_j, except_self=True)
                loss_dict["contrast_loss"] = loss_dict["contrast_posloss"] + loss_dict["contrast_negloss"]
            elif cons_type == "jac":
                x0 = beta_t * torch.randn_like(x1) + alpha_t * x1
                loss_dict["contrast_loss"] = jacloss(x0, x1, alpha_t, dot_alpha, beta_t, dot_beta).mean(dim=0)
            elif cons_type == "lya":
                x0 = beta_t * torch.randn_like(x1) + alpha_t * x1
                j_odsq, tr_j = lyaloss(x0, x1, alpha_t, dot_alpha, beta_t, dot_beta)
                loss_dict["j_odsq"], loss_dict["tr_j"] = j_odsq.mean(dim=0), tr_j.mean(dim=0)
                loss_dict["contrast_loss"] = loss_dict["j_odsq"] + loss_dict["tr_j"]
            elif cons_type == "no":
                x0 = beta_t * torch.randn_like(x1) + alpha_t * x1
                loss_dict["contrast_loss"] = 0. * InfoNCE(x0, x1, not args.no_ln_contrast)
            else:
                raise NotImplementedError


            ae_loss, tloss_dict = loss_fn(targets, reconstructions, posteriors, epoch, "generator")
            loss_dict.update(tloss_dict)
            # Process loss dictionary
            autoencoder_logs = {}
            for k, v in loss_dict.items():
                if k in ["discriminator_factor", "d_weight"]:
                    autoencoder_logs[k] = v.cpu().item() if isinstance(v, Tensor) else v
                else:
                    autoencoder_logs[k] = dist.all_reduce_mean(v)

            GLOBAL_TRAIN_STEP = min(GLOBAL_TRAIN_STEP, 2000)
            # * min(1, (10000**(GLOBAL_TRAIN_STEP/2000 - 1)))
            loss = ae_loss + args.contrast_weight * loss_dict["contrast_loss"]
            GLOBAL_TRAIN_STEP += 1
            loss_dict.update(autoencoder_logs)

        # backward pass for generator
        grad_norm = loss_scaler(loss, optimizer, args.grad_clip, model.parameters())

        # update ema model
        ema_model.step(model)

        # train discriminator if needed
        discriminator_logs = {}
        if epoch >= args.discriminator_start_epoch:
            # this loss module assumes that both x and reconstructed are in [0, 1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                discriminator_loss, loss_dict_discriminator = loss_fn(
                    targets, reconstructions, posteriors, epoch, mode="discriminator"
                )

            # Gather the losses across all processes for logging
            for k, v in loss_dict_discriminator.items():
                if k in ["logits_real", "logits_fake"]:
                    discriminator_logs[k] = v.cpu().item() if isinstance(v, Tensor) else v
                else:
                    discriminator_logs[k] = dist.all_reduce_mean(v)

            loss_dict.update(discriminator_logs)

            discriminator_grad_norm = discriminator_loss_scaler(
                discriminator_loss,
                discriminator_optimizer,
                args.grad_clip,
                loss_fn.parameters(),
            )
        else:
            discriminator_grad_norm = 0.0

        # Synchronize and log metrics
        torch.cuda.synchronize()
        loss_dict_reduced = {k: dist.all_reduce_mean(v) for k, v in loss_dict.items()}
        loss_dict_reduced.pop("total_loss", None)
        total_loss_reduced = sum(loss for k, loss in loss_dict_reduced.items() if "loss" in k)

        # Update metrics
        samples_per_second_per_gpu = args.batch_size * (step + 1) / (time.perf_counter() - start_time)
        samples_per_second = samples_per_second_per_gpu * args.world_size

        metric_logger.update(
            loss=total_loss_reduced,
            grad_norm=grad_norm,
            discriminator_grad_norm=discriminator_grad_norm,
            lr=optimizer.param_groups[0]["lr"],
            **loss_dict_reduced,
            **{"samples/s/gpu": samples_per_second_per_gpu, "samples/s": samples_per_second},
        )

        # Log to writer
        if wandb_logger is not None and step % args.print_freq == 0:
            log_dict = {
                "loss": total_loss_reduced,
                **loss_dict_reduced,
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "discriminator_grad_norm": discriminator_grad_norm,
                "samples_per_sec_per_gpu": samples_per_second_per_gpu,
                "samples_per_sec": samples_per_second,
            }
            wandb_logger.update(log_dict, step=calib_global_step)

    metric_logger.synchronize_between_processes()
    logger.info(f"Averaged stats: {metric_logger}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}

def grad_leak(x, ratio: float=0.01):
    return ratio * x + (1-ratio) * x.detach() 

class DistributedBarlowTwinsLoss(nn.Module):
    def __init__(self, use_norm=False):
        super(DistributedBarlowTwinsLoss, self).__init__()
        self.use_norm = use_norm
        self.world_size = torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1
        self.rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0

    @torch.compile
    def covmat(self, a: Tensor, b: Tensor):
        if self.use_norm:
            a = (a-a.mean(dim=0))/(a.std(dim=0).clamp_min_(1e-3))
            b = (b-b.mean(dim=0))/(b.std(dim=0).clamp_min_(1e-3))
        B, D = a.shape[0], a.shape[1]
        cov = ((B**-0.5) * a.T) @ ((B**-0.5) * b)
        diag = torch.diag(cov)
        nondiag = cov.flatten()[1:].reshape(D-1,D+1)[:, :-1] # (D-1, D)
        return diag, nondiag

    def forward(self, z1: Tensor, z2: Tensor, use_global: bool=True):

        z1 = z1.flatten(1, -1)
        z2 = z2.flatten(1, -1)

        if self.world_size > 1 and use_global:
            with torch.no_grad():
                z1_gathered = [torch.zeros_like(z1) for _ in range(self.world_size)]
                z2_gathered = [torch.zeros_like(z2) for _ in range(self.world_size)]
                torch.distributed.all_gather(z1_gathered, z1.detach())
                torch.distributed.all_gather(z2_gathered, z2.detach())

            z1_gathered[self.rank] = z1 # each process keep self gradient only
            z2_gathered[self.rank] = z2 # keep self gradient only

            # Concatenate all gathered tensors
            z1_all = torch.cat(z1_gathered, dim=0)
            z2_all = torch.cat(z2_gathered, dim=0)
        else:
            # If not distributed, use local tensors
            z1_all = z1
            z2_all = z2
        
        return self.covmat(z1_all, z2_all)


import torch

@torch.no_grad()
def effective_rank(matrix):
    with torch.no_grad():
        mat_gathered = [torch.zeros_like(matrix) for _ in range(dist.get_world_size())]
        torch.distributed.all_gather(mat_gathered, matrix)
        matrix = torch.cat(mat_gathered, dim=0)
    S = torch.linalg.svdvals(matrix.to(torch.float))
    S_normalized = S / (S.sum()+1e-6)
    entropy = -(S_normalized * torch.log(S_normalized + 1e-6)).sum()
    # effective_rank = torch.exp(entropy)
    return entropy

def train_one_epoch_flowtok(
    args: argparse.Namespace,
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    loss_scaler: misc.NativeScalerWithGradNormCount,
    wandb_logger: WandbLogger | None,
    epoch: int,
    ema_model: torch.nn.Module,
    loss_fn: torch.nn.Module,
    discriminator_optimizer: torch.optim.Optimizer,
    discriminator_loss_scaler: misc.NativeScalerWithGradNormCount,
    dinov3: torch.nn.Module
):
    from utils.dino_augmentation import DinoAug, DinoCrop
    from models.UniFlowTok import vfloss
    args.no_perturb = (args.mask_ratio + args.noise_ratio) < 1e-3
    #torch.autograd.set_detect_anomaly(True)
    #torch._dynamo.config.disable = True
    torch.cuda.empty_cache()
    model.train(True)
    ema_model.eval()
    dinov3.eval()

    IMAGENETMEAN = torch.tensor((0.485, 0.456, 0.406)).reshape(-1, 1, 1).cuda()
    IMAGENETSTD = torch.tensor((0.229, 0.224, 0.225)).reshape(-1, 1, 1).cuda()

    def to_IMAGENET_NORMAL(x):
        return (x-IMAGENETMEAN)/IMAGENETSTD

    metric_file = os.path.join(args.log_dir, "training_metrics.json")
    metric_logger = MetricLogger(delimiter="  ", output_file=metric_file, prefetch=True)
    metric_logger.add_meter("lr", SmoothedValue(1, "{value:.6f}"))
    metric_logger.add_meter("samples/s/gpu", SmoothedValue(args.print_freq, "{avg:.2f}"))
    steps_per_epoch = len(data_loader)
    header = f"Epoch: [{epoch}]"
    logger.info(f"log dir: {args.log_dir}")
    start_time = time.perf_counter()

    btloss = DistributedBarlowTwinsLoss()

    for step, data_dict in enumerate(metric_logger.log_every(data_loader, args.print_freq, header)):
        # calibrate 1 epoch = 1000 iterations regardless of batch size
        frac_epoch = step / steps_per_epoch + epoch  # fraction of the current epoch
        calib_global_step = int(frac_epoch * 1000)
        x = data_dict["img"]
        x = DinoCrop(0.5*x + 0.5) * 2 - 1
        x_aug = DinoAug(0.5*x + 0.5) * 2 -1

        optimizer.zero_grad(set_to_none=True)
        discriminator_optimizer.zero_grad(set_to_none=True)

        # Adjust learning rates
        misc.adjust_learning_rate(optimizer, frac_epoch, args)
        misc.adjust_learning_rate(discriminator_optimizer, frac_epoch, args, is_discriminator=True)

        WARMUP_EPOCH = args.warmup_epochs
        # Forward pass and generator loss
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if args.train_decoder_only:
                z, t, pathnoise, y, velopred, (align_loss1, align_loss3), z_align2, (rec_img1, rec_z3, cls_pred), dec_z, aug_encz = model(x, label=data_dict["label"], z_align=None, checkpoint=True)
                loss_dict = {"diff_loss": (velopred - grad_leak(z-pathnoise, args.diff_leak)).square().mean()}
                loss = loss_dict["diff_loss"]
            else:
                if args.align2_weight > 0:
                    with torch.no_grad():
                        x_dino = to_IMAGENET_NORMAL(x*0.5 + 0.5)
                        z_dinov3 = dinov3(x_dino).last_hidden_state
                        z_dinov3 = z_dinov3
                else: 
                    z_dinov3 = None
                
                with torch.no_grad():
                    if not args.train_decoder_only:
                        direct_z, enc_z = ema_model.forward(x, label=data_dict["label"], z_align=z_dinov3, checkpoint=False, enc_only=True)
                    else:
                        direct_z, enc_z = model.module.forward(x, label=data_dict["label"], z_align=z_dinov3, checkpoint=False, enc_only=True)
                
                z, t, pathnoise, y, velopred, (align_loss1, align_loss3), z_align2, (rec_img1, rec_z3, cls_pred), dec_z, aug_encz, enc_mask = model(x_aug, label=data_dict["label"], z_align=None, checkpoint=True)
                
                re_direct_z, re_enc_z = ema_model.forward(y, label=data_dict["label"], z_align=z_dinov3, checkpoint=True, enc_only=True)
                if True:# args.no_perturb:
                    z_nonoise = z
                else:
                    z, z_nonoise = z

                B = z_nonoise.shape[0]
                D = z_nonoise.flatten(1, -1).shape[1]

                targets = x * 0.5 + 0.5
                reconstructions = y * 0.5 + 0.5

                if args.align2_weight > 0:
                    y_dino = to_IMAGENET_NORMAL(y*0.5 + 0.5)
                    y_dino = dinov3(y_dino).last_hidden_state
                    y_dino = y_dino

                if args.cov_weight > 0:
                    cov_diag, cov_nondiag = btloss.forward(z, z)
                    align_diag, align_nondiag = btloss.forward(aug_encz.flatten(1, -1).transpose(0, 1), aug_encz.flatten(1, -1).transpose(0, 1), use_global=False)
                    byol_pos, byol_nondiag = (velopred - (z_nonoise-pathnoise)).square().mean(), cov_nondiag

                loss_dict = {}
                if align_loss1 is not None and args.align_layers > 0:
                    loss_dict.update({
                            "align_loss1": align_loss1.mean(),
                            # "align_loss2": align_loss2.mean(),
                            "align_loss3": align_loss3.mean(),
                        })
                if args.align2_weight > 0:
                    loss_dict["vf_align"] = 1 - F.cosine_similarity(z_align2, z_dinov3[:, 5:], dim=-1).mean()

                # tmpt = t.clamp(min=0.01, max=0.99)
                # inv_t_distribution = 1/(0.1 + 0.9 * (2*3.14)**(-0.5) / (tmpt * (1-tmpt)) * torch.exp(-0.5 * torch.log(tmpt/(1-tmpt)).square()))
                recon_time_weight = 1 
                diff_time_weight = 1 
                if args.cov_weight > 0:                            
                    cov_neg = (cov_nondiag).square()
                    cov_pos = (1-cov_diag).square()
                    align_neg = (align_nondiag).square()
                loss_dict.update({
                    # "z_er": effective_rank(z.flatten(1, -1)),
                    # "zd_er": effective_rank(direct_z.flatten(1, -1)),
                    # "zp_er": effective_rank(rec_z3.flatten(1, -1)),
                    # "zf_er": effective_rank(rec_z3.flatten(1, -1) + pathnoise.flatten(1, -1)),
                    "cls_loss": F.cross_entropy(cls_pred, data_dict["label"].flatten(), label_smoothing=0.1),
                    "selfperc_z": (re_enc_z - enc_z).square().mean(dim=-1).mean(),
                    "selfperc_enc_z": ((re_direct_z - direct_z).square().mean(dim=-1) * diff_time_weight).mean(),
                    # "rec_aux1": (rec_img1 - x_aug).square().mean(),
                    "enc_dec_align": (dec_z - enc_z).square().mean(dim=-1)[enc_mask].mean(dim=-1),
                    "rec_auxz3": ((rec_z3 - direct_z).square().mean(dim=-1) * diff_time_weight)[enc_mask].mean(dim=-1),
                    #((rec_z3 + pathnoise - direct_z).square().flatten(1, -1).mean(dim=-1) * diff_time_weight).mean(dim=-1),
                    "diff_loss": (velopred - grad_leak(z-pathnoise, args.diff_leak)).square().mean()})
                if args.align2_weight > 0:
                    loss_dict["perceptual"] = ((1 - F.cosine_similarity(z_dinov3, y_dino, dim=-1).mean(dim=-1)) * recon_time_weight).mean(dim=-1)
                if args.cov_weight > 0:
                    loss_dict.update(
                        {
                            "byol_pos": byol_pos,
                            "byol_neg": (byol_nondiag).square().mean(),
                            "cov_pos": cov_pos.mean(),# + cov_pos.amax(dim=-1).mean(),
                            "cov_neg": cov_neg.mean(),# + cov_neg.amax(dim=-1).mean(),
                            "align_neg": align_neg.mean(),# + align_neg.amax(dim=-1).mean(),
                        }
                    )
                loss, tloss_dict = loss_fn(targets, reconstructions, None, epoch, "generator")
                loss_dict.update(tloss_dict)
                
                diff_weight = args.diff_weight # max(0, min(frac_epoch - WARMUP_EPOCH, 1)) * 

                # loss = loss + 16 * loss_dict["reconstruction_l2_weighted"]
                loss = loss + loss_dict["selfperc_z"] + loss_dict["selfperc_enc_z"]
                
                if args.align2_weight > 0:
                    loss = loss + loss_dict["perceptual"]
                    loss = loss + loss_dict["vf_align"]
                loss = loss + args.cls_weight * loss_dict["cls_loss"]
                if args.denoise_weight > 0:
                    # loss = loss + 0.25 * args.reconstruction_weight * loss_dict["rec_aux1"]
                    loss = loss +  args.denoise_weight * loss_dict["enc_dec_align"]
                loss = loss +  loss_dict["rec_auxz3"]
                loss = loss + diff_weight * loss_dict["diff_loss"]
                if args.cov_weight > 0:
                    loss = loss + args.diffbyol_weight * loss_dict["byol_pos"] + args.byol_weight * loss_dict["byol_neg"]
                    loss = loss + args.cov_weight * loss_dict["cov_pos"] + args.cov_weight * loss_dict["cov_neg"] + args.cov_weight * loss_dict["align_neg"]
                if "align_loss1" in loss_dict:
                    loss = loss + args.align1_weight * loss_dict["align_loss1"]
                    loss = loss + args.align3_weight * loss_dict["align_loss3"]

            # Process loss dictionary
            autoencoder_logs = {}
            for k, v in loss_dict.items():
                if k in ["discriminator_factor", "d_weight"]:
                    autoencoder_logs[k] = v.cpu().item() if isinstance(v, Tensor) else v
                else:
                    autoencoder_logs[k] = dist.all_reduce_mean(v)

            loss_dict.update(autoencoder_logs)

        # backward pass for generator
        grad_norm = loss_scaler(loss, optimizer, args.grad_clip, model.parameters())

        # update ema model
        if WARMUP_EPOCH > 0:
            ema_model.step(model, decay=min(1-(1-args.ema_rate) ** (frac_epoch/WARMUP_EPOCH), args.ema_rate))
        else:
            ema_model.step(model, decay=args.ema_rate)

        # train discriminator if needed
        discriminator_logs = {}
        if epoch >= args.discriminator_start_epoch and not args.train_decoder_only:
            # this loss module assumes that both x and reconstructed are in [0, 1]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                discriminator_loss, loss_dict_discriminator = loss_fn(
                    targets, reconstructions, None, epoch, mode="discriminator"
                )

            # Gather the losses across all processes for logging
            for k, v in loss_dict_discriminator.items():
                if k in ["logits_real", "logits_fake"]:
                    discriminator_logs[k] = v.cpu().item() if isinstance(v, Tensor) else v
                else:
                    discriminator_logs[k] = dist.all_reduce_mean(v)

            loss_dict.update(discriminator_logs)

            discriminator_grad_norm = discriminator_loss_scaler(
                discriminator_loss,
                discriminator_optimizer,
                args.grad_clip,
                loss_fn.parameters(),
            )
        else:
            discriminator_grad_norm = 0.0

        # Synchronize and log metrics
        torch.cuda.synchronize()
        loss_dict_reduced = {k: dist.all_reduce_mean(v) for k, v in loss_dict.items()}
        loss_dict_reduced.pop("total_loss", None)
        total_loss_reduced = sum(loss for k, loss in loss_dict_reduced.items() if "loss" in k)

        # Update metrics
        samples_per_second_per_gpu = args.batch_size * (step + 1) / (time.perf_counter() - start_time)
        samples_per_second = samples_per_second_per_gpu * args.world_size

        metric_logger.update(
            loss=total_loss_reduced,
            grad_norm=grad_norm,
            discriminator_grad_norm=discriminator_grad_norm,
            lr=optimizer.param_groups[0]["lr"],
            **loss_dict_reduced,
            **{"samples/s/gpu": samples_per_second_per_gpu, "samples/s": samples_per_second},
        )

        # Log to writer
        if wandb_logger is not None and step % args.print_freq == 0:
            log_dict = {
                "loss": total_loss_reduced,
                **loss_dict_reduced,
                "lr": optimizer.param_groups[0]["lr"],
                "grad_norm": grad_norm,
                "discriminator_grad_norm": discriminator_grad_norm,
                "samples_per_sec_per_gpu": samples_per_second_per_gpu,
                "samples_per_sec": samples_per_second,
            }
            wandb_logger.update(log_dict, step=calib_global_step)

    metric_logger.synchronize_between_processes()
    logger.info(f"Averaged stats: {metric_logger}")
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


def get_img_save_format(grid, max_pixels=2_000_000):
    grid_height, grid_width = grid.shape[-2:]
    total_pixels = grid_height * grid_width
    return "jpg" if total_pixels > max_pixels else "png"


@torch.inference_mode()
def to_uint8_numpy(tensor: Tensor) -> np.ndarray:
    return (tensor * 255.0).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

@torch.inference_mode()
def visualize_generator(
    args: argparse.Namespace,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    tokenizer: torch.nn.Module,
    epoch: int,
    use_emas: list[bool] = [True],
):
    model.eval()
    if args.class_of_interest is not None:
        assert all(0 <= c < args.num_classes for c in args.class_of_interest)
        class_labels = torch.tensor(args.class_of_interest, device="cuda", dtype=torch.long)
    else:
        class_labels = torch.randint(args.num_classes, (8,), device="cuda")

    n_samples = len(class_labels)

    for use_ema in use_emas:
        if use_ema:
            ema_model.store(model)
            ema_model.copy_to(model)

        for cfg in [args.cfg, 1.0]:
            logger.info(f"Generating images with cfg={cfg}, n_imgs={n_samples}, ema={use_ema}")
            generated_images = generate_images(args, model, tokenizer, labels=class_labels, cfg=cfg)
            generated_images = dist.concat_all_gather(generated_images).cpu()

            if dist.is_main_process():
                grid = torchvision.utils.make_grid(generated_images, n_samples, 8, pad_value=1)
                format = get_img_save_format(grid)
                outpath = os.path.join(args.vis_dir, f"ep{epoch:04d}_cfg={cfg}_ema={use_ema}.{format}")
                torchvision.utils.save_image(grid, outpath)
                logger.info(f"Saved at {outpath}")

            torch.distributed.barrier()
            torch.cuda.empty_cache()

        if use_ema:
            ema_model.restore(model)

    torch.distributed.barrier()
    torch.cuda.empty_cache()


@torch.inference_mode()
def visualize_tokenizer(
    args: argparse.Namespace,
    model: torch.nn.Module,
    ema_model: torch.nn.Module | None,
    data_dict: dict[str, Tensor],
    epoch: int = 0,
    split: str = "val",
    use_emas: list[bool] = [True],
):
    torch.cuda.empty_cache()
    world_size = dist.get_world_size()
    if world_size <= 8:
        n_vis = 128 // world_size
    else:
        n_vis = 16 // world_size
    n_vis = max(n_vis, 1)
    if "img" not in data_dict:
        return
    images = data_dict["img"][:n_vis].cuda()
    model.eval()
    for use_ema in use_emas:
        if use_ema and ema_model is not None:
            ema_model.store(model)
            ema_model.copy_to(model)
        logger.info(f"Autoencoding images with ema={use_ema}, n_imgs={len(images)}")
        tokens = model.tokenize(images)
        reconstructed_images = model.detokenize(tokens)
        reconstructed_images = dist.concat_all_gather(reconstructed_images).cpu()
        original_images = images * 0.5 + 0.5
        original_images = dist.concat_all_gather(original_images).cpu()
        # interleave original and reconstructed images
        if dist.is_main_process():
            to_zip = [original_images]
            to_zip.append(reconstructed_images)
            print("vis loss", (original_images - reconstructed_images).square().mean().item())
            interleaved_images = torch.cat(
                [torch.stack(tensors, dim=0) for tensors in zip(*to_zip)],
                dim=0,
            ).view(-1, *original_images.shape[1:])
            row_mult = 1 if len(to_zip) >= 8 else 4
            grid = torchvision.utils.make_grid(
                interleaved_images, nrow=len(to_zip) * row_mult, padding=8, pad_value=1
            )
            outpath = os.path.join(args.vis_dir, f"ep{epoch:04d}_ema={use_ema}_{split}.jpg")
            torchvision.utils.save_image(grid, outpath)
            logger.info(f"Saved visualization at {outpath}")

        torch.distributed.barrier()
        torch.cuda.empty_cache()

        if use_ema and ema_model is not None:
            ema_model.restore(model)


@torch.inference_mode()
def visualize_flowtok(
    args: argparse.Namespace,
    model: torch.nn.Module,
    ema_model: torch.nn.Module | None,
    data_dict: dict[str, Tensor],
    epoch: int = 0,
    split: str = "val",
    use_emas: list[bool] = [True],
):
    torch.cuda.empty_cache()
    world_size = dist.get_world_size()
    if world_size <= 8:
        n_vis = 128 // world_size
    else:
        n_vis = 16 // world_size
    n_vis = max(n_vis, 1)
    if "img" not in data_dict:
        return
    images = data_dict["img"][:n_vis].cuda()
    labels = data_dict["label"][:n_vis].cuda()
    model.eval()
    for use_ema in use_emas:
        if use_ema and ema_model is not None:
            ema_model.store(model)
            ema_model.copy_to(model)
        logger.info(f"Autoencoding images with ema={use_ema}, n_imgs={len(images)}")
        reconstructed_images = model.generate(labels)
        reconstructed_images = dist.concat_all_gather(reconstructed_images).cpu()
        original_images = images * 0.5 + 0.5
        original_images = dist.concat_all_gather(original_images).cpu()
        # interleave original and reconstructed images
        if dist.is_main_process():
            to_zip = [original_images]
            to_zip.append(reconstructed_images)
            interleaved_images = torch.cat(
                [torch.stack(tensors, dim=0) for tensors in zip(*to_zip)],
                dim=0,
            ).view(-1, *original_images.shape[1:])
            row_mult = 1 if len(to_zip) >= 8 else 4
            grid = torchvision.utils.make_grid(
                interleaved_images, nrow=len(to_zip) * row_mult, padding=8, pad_value=1
            )
            outpath = os.path.join(args.vis_dir, f"flowtok_gen_ep{epoch:04d}_ema={use_ema}_{split}.jpg")
            torchvision.utils.save_image(grid, outpath)
            logger.info(f"Saved visualization at {outpath}")
        '''
        tokens = model.tokenize(images, no_reshape=True)
        z = torch.randn_like(tokens)
        STEP = 20
        for step in range(1, STEP + 1):
            alpha_t_1 = (step-1)/STEP
            alpha_t = (step)/STEP
            reconstructed_images, re_z = model.sample_one_step(z, labels, torch.zeros_like(labels, dtype=torch.float) + alpha_t_1)
            z = re_z #z + ((alpha_t - alpha_t_1)/(1-alpha_t_1))*(re_z - z)
            reconstructed_images = dist.concat_all_gather(reconstructed_images).cpu()
            original_images = images * 0.5 + 0.5
            original_images = dist.concat_all_gather(original_images).cpu()
            # interleave original and reconstructed images
            if dist.is_main_process():
                to_zip = [original_images]
                to_zip.append(reconstructed_images)
                interleaved_images = torch.cat(
                    [torch.stack(tensors, dim=0) for tensors in zip(*to_zip)],
                    dim=0,
                ).view(-1, *original_images.shape[1:])
                row_mult = 1 if len(to_zip) >= 8 else 4
                grid = torchvision.utils.make_grid(
                    interleaved_images, nrow=len(to_zip) * row_mult, padding=8, pad_value=1
                )
                outpath = os.path.join(args.vis_dir, f"flowtok_gen_ep{epoch:04d}_ema={use_ema}_{split}_{step}.jpg")
                torchvision.utils.save_image(grid, outpath)
                logger.info(f"Saved visualization at {outpath}")
        '''
        torch.distributed.barrier()
        torch.cuda.empty_cache()

        if use_ema and ema_model is not None:
            ema_model.restore(model)


@torch.inference_mode()
def generate_images(
    args: argparse.Namespace,
    generator: torch.nn.Module,
    tokenizer: torch.nn.Module | None,
    labels: list[int] | Tensor,
    cfg: float = 1.0,
):
    if not isinstance(labels, Tensor):
        labels = torch.tensor(labels, dtype=torch.long).to("cuda")
    generator = generator.eval().to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        generated = generator.generate(n_samples=len(labels), cfg=cfg, labels=labels, args=args)
        if tokenizer is not None:
            generated = tokenizer.detokenize(generated)
    return generated


def get_start_end_indices(total_samples, num_processes, rank):
    """compute the start and end indices for each rank to distribute work evenly"""
    # calculate base number of samples per process
    base = total_samples // num_processes
    # handle remainder samples that need to be distributed
    remainder = total_samples % num_processes
    
    # ranks with index < remainder get one extra sample
    if rank < remainder:
        start_idx = rank * (base + 1)
        end_idx = start_idx + base + 1
    else:
        # remaining ranks get the base number of samples
        start_idx = rank * base + remainder
        end_idx = start_idx + base
    return start_idx, end_idx


@torch.inference_mode()
def evaluate_generator(
    args: argparse.Namespace,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    tokenizer: torch.nn.Module | None,
    epoch: int,
    wandb_logger: WandbLogger | None,
    use_ema: bool = True,
    cfg: float | None = None,
    num_images: int = 50000,
):
    model.eval()
    if tokenizer is not None:
        tokenizer.eval()
    cfg = cfg or args.cfg  # use the cfg from the args if not provided
    eval_dir = f"{args.eval_dir}/epoch_{epoch:03d}_use_ema={use_ema}-cfg={cfg}"
    eval_start_time = time.perf_counter()
    world_size, rank = dist.get_world_size(), dist.get_global_rank()
    per_gpu_bsz = args.eval_bsz
    device = torch.device("cuda")
    if rank == 0:
        os.makedirs(eval_dir, exist_ok=True)

    # get the start and end indices for this rank
    start_idx, end_idx = get_start_end_indices(num_images, world_size, rank)
    samples_per_gpu = end_idx - start_idx

    # calculate the number of batches needed
    n_batches = (samples_per_gpu + per_gpu_bsz - 1) // per_gpu_bsz

    if use_ema:
        logger.info("Using EMA model for evaluation.")
        ema_model.store(model)
        ema_model.copy_to(model)

    # prepare for image generation
    if args.force_class_of_interest:
        all_classes = args.class_of_interest
        num_classes = len(all_classes)
    else:
        all_classes = list(range(args.num_classes))
        num_classes = args.num_classes
    num_repeats = (num_images + num_classes - 1) // num_classes
    all_classes = (all_classes * num_repeats)[: num_images]
    all_classes = np.array(all_classes, dtype=np.int64)

    rank_classes = all_classes[start_idx:end_idx]

    logger.info("Generating images for evaluation...")
    logger.info(f"{world_size=}, {rank=}, {samples_per_gpu=}, {n_batches=}, {per_gpu_bsz=}")
    n_sampling_steps = args.num_sampling_steps
    temperature = args.temperature
    num_iter = args.num_iter
    logger.info(
        f"Setting: {use_ema=}, {cfg=}, {n_sampling_steps=}, {num_iter=} {num_images=}, {temperature=}"
    )
    gen_time, save_time, gen_cnt = 0, 0, 0
    gen_start = time.perf_counter()

    for cur_idx in trange(n_batches, desc=f"Rank{rank}", position=rank):
        # get the start and end indices for this batch
        batch_start = cur_idx * per_gpu_bsz
        batch_end = min(batch_start + per_gpu_bsz, samples_per_gpu)
        y = torch.from_numpy(rank_classes[batch_start:batch_end]).long().to(device)

        # Generate samples
        start_time = time.perf_counter()
        samples = generate_images(args, model, tokenizer, labels=y, cfg=cfg)
        gen_time += time.perf_counter() - start_time
        gen_cnt += len(samples)
        samples = to_uint8_numpy(samples)

        img_per_gpu_per_sec = gen_cnt / gen_time
        elapsed_time = time.perf_counter() - gen_start
        eta = elapsed_time / (cur_idx + 1) * (n_batches - cur_idx - 1)
        logger.info(
            f"[{cur_idx+1}/{n_batches}] Generated {gen_cnt} images in {gen_time:.2f}s. "
            f"Images per second per gpu: {img_per_gpu_per_sec:.4f}. "
            f"Seconds per image: {gen_time / gen_cnt:.4f}. "
            f"Elapsed time: {str(datetime.timedelta(seconds=elapsed_time))} "
            f"ETA (save time included): {str(datetime.timedelta(seconds=eta))}"
        )
        logger.info(f"FIDs will be logged to {args.log_dir}/eval_summary.txt")

        # save generated images
        start_time = time.perf_counter()
        for i, sample in enumerate(samples):
            global_index = start_idx + batch_start + i
            Image.fromarray(sample).save(f"{eval_dir}/{global_index:06d}.png")
        save_time += time.perf_counter() - start_time
        del samples
        torch.cuda.empty_cache()

    # synchronize across processes
    torch.distributed.barrier()
    gen_time_str = str(datetime.timedelta(seconds=gen_time))
    save_time_str = str(datetime.timedelta(seconds=save_time))
    img_per_gpu_per_sec = samples_per_gpu / gen_time if gen_time > 0 else 0
    sec_per_img = gen_time / samples_per_gpu if samples_per_gpu > 0 else 0
    logger.info(
        f"Generation finishes. "
        f"Gen time: {gen_time_str}, Save time: {save_time_str}, "
        f"Images per GPU per second: {img_per_gpu_per_sec:.4f}, "
        f"Seconds per image: {sec_per_img:.4f}, "
        f"Images per second: {img_per_gpu_per_sec * world_size:.4f}"
    )
    if rank == 0:
        num_imgs = len(os.listdir(eval_dir))
        # sanity check to make sure the number of images is correct
        logger.info(f"Final number of images: {num_imgs}")

    # restore EMA parameters
    if use_ema:
        ema_model.restore(model)

    torch.distributed.barrier()
    if rank == 0:
        metrics_dict = evaluate_FID(eval_dir, None, fid_stats_path=args.fid_stats_path)
        fid = metrics_dict["frechet_inception_distance"]
        inception_score = metrics_dict["inception_score_mean"]
        if wandb_logger is not None:
            log_dict = {
                f"eval/FID_ema={use_ema}-nimgs={num_imgs}-cfg={cfg}": fid,
                f"eval/IS_ema={use_ema}-nimgs={num_imgs}-cfg={cfg}": inception_score,
                f"eval/Img_per_sec_per_gpu_ema={use_ema}-nimgs={num_imgs}-cfg={cfg}": img_per_gpu_per_sec,
                f"eval/Sec_per_img_ema={use_ema}-nimgs={num_imgs}-cfg={cfg}": sec_per_img,
            }
            wandb_logger.update(log_dict, step=epoch * 1000)
            logger.info(f"Logged evaluation metrics: {log_dict}")
        log_str = f"Epoch {epoch}, {use_ema=}, {cfg=}, num_iter={num_iter}, temperature={temperature}, num_sampling_steps={n_sampling_steps}, {num_imgs=}, fid={fid}, is={inception_score}"
        with open(f"{args.log_dir}/eval_summary.txt", "a") as f:
            f.write(log_str + "\n")

    # ensure evaluation is done before cleanup
    torch.distributed.barrier()

    # distributed cleanup
    if not args.keep_eval_folder:
        start_time = time.perf_counter()
        # each GPU removes only its own files
        subset_files = [f"{eval_dir}/{index:06d}.png" for index in range(start_idx, end_idx)]
        for file_path in subset_files:
            try:
                os.remove(file_path)
            except FileNotFoundError:
                pass

        # ensure all processes wait here before proceeding
        torch.distributed.barrier()

        # rank 0 removes the directories if they are empty
        if rank == 0:
            if not os.listdir(eval_dir):
                os.rmdir(eval_dir)
            logger.info(f"Removed evaluation folder: {eval_dir}")
        logger.info(f"Cleanup time: {time.perf_counter() - start_time:.2f}s")

    # ensure all processes wait here before proceeding
    torch.distributed.barrier()
    torch.cuda.empty_cache()
    time_str = str(datetime.timedelta(seconds=time.perf_counter() - eval_start_time))
    logger.info(f"Total evaluation time (gen+save+cleanup): {time_str}")
    logger.info(f"Results saved in {args.log_dir}/eval_summary.txt")
    return {"fid": fid, "is": inception_score} if rank == 0 else None


@torch.inference_mode()
def evaluate_flowtok(
    args: argparse.Namespace,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    epoch: int,
    wandb_logger: WandbLogger | None,
    use_ema: bool = True,
    cfg: float | None = None,
    num_images: int = 50000,
    cfg_start_interval: float =0.1,
):
    torch.cuda.empty_cache()
    model.eval()
    cfg = cfg or args.cfg  # use the cfg from the args if not provided
    eval_dir = f"{args.eval_dir}/epoch_{epoch:03d}_use_ema={use_ema}-cfg={cfg}-csi={cfg_start_interval}-n={num_images}"
    eval_start_time = time.perf_counter()
    world_size, rank = dist.get_world_size(), dist.get_global_rank()
    per_gpu_bsz = args.eval_bsz
    device = torch.device("cuda")
    if rank == 0:
        os.makedirs(eval_dir, exist_ok=True)

    # get the start and end indices for this rank
    start_idx, end_idx = get_start_end_indices(num_images, world_size, rank)
    samples_per_gpu = end_idx - start_idx

    # calculate the number of batches needed
    n_batches = (samples_per_gpu + per_gpu_bsz - 1) // per_gpu_bsz

    if use_ema:
        logger.info("Using EMA model for evaluation.")
        ema_model.store(model)
        ema_model.copy_to(model)

    # prepare for image generation
    if args.force_class_of_interest:
        all_classes = args.class_of_interest
        num_classes = len(all_classes)
    else:
        all_classes = list(range(args.num_classes))
        num_classes = args.num_classes
    num_repeats = (num_images + num_classes - 1) // num_classes
    all_classes = (all_classes * num_repeats)[: num_images]
    all_classes = np.array(all_classes, dtype=np.int64)

    rank_classes = all_classes[start_idx:end_idx]

    logger.info("Generating images for evaluation...")
    logger.info(f"{world_size=}, {rank=}, {samples_per_gpu=}, {n_batches=}, {per_gpu_bsz=}")
    logger.info(
        f"Setting: {use_ema=}, {cfg=}, {num_images=}"
    )
    gen_time, save_time, gen_cnt = 0, 0, 0
    gen_start = time.perf_counter()

    for cur_idx in trange(n_batches, desc=f"Rank{rank}", position=rank):
        # get the start and end indices for this batch
        batch_start = cur_idx * per_gpu_bsz
        batch_end = min(batch_start + per_gpu_bsz, samples_per_gpu)
        y = torch.from_numpy(rank_classes[batch_start:batch_end]).long().to(device)

        # Generate samples
        start_time = time.perf_counter()
        samples = model.generate(y, cfg=cfg, cfg_start_interval=cfg_start_interval)
        gen_time += time.perf_counter() - start_time
        gen_cnt += len(samples)
        samples = to_uint8_numpy(samples)

        img_per_gpu_per_sec = gen_cnt / gen_time
        elapsed_time = time.perf_counter() - gen_start
        eta = elapsed_time / (cur_idx + 1) * (n_batches - cur_idx - 1)
        logger.info(
            f"[{cur_idx+1}/{n_batches}] Generated {gen_cnt} images in {gen_time:.2f}s. "
            f"Images per second per gpu: {img_per_gpu_per_sec:.4f}. "
            f"Seconds per image: {gen_time / gen_cnt:.4f}. "
            f"Elapsed time: {str(datetime.timedelta(seconds=elapsed_time))} "
            f"ETA (save time included): {str(datetime.timedelta(seconds=eta))}"
        )
        logger.info(f"FIDs will be logged to {args.log_dir}/eval_summary.txt")

        # save generated images
        start_time = time.perf_counter()
        for i, sample in enumerate(samples):
            global_index = start_idx + batch_start + i
            Image.fromarray(sample).save(f"{eval_dir}/{global_index:06d}.png")
        save_time += time.perf_counter() - start_time
        del samples
        torch.cuda.empty_cache()

    # synchronize across processes
    torch.distributed.barrier()
    gen_time_str = str(datetime.timedelta(seconds=gen_time))
    save_time_str = str(datetime.timedelta(seconds=save_time))
    img_per_gpu_per_sec = samples_per_gpu / gen_time if gen_time > 0 else 0
    sec_per_img = gen_time / samples_per_gpu if samples_per_gpu > 0 else 0
    logger.info(
        f"Generation finishes. "
        f"Gen time: {gen_time_str}, Save time: {save_time_str}, "
        f"Images per GPU per second: {img_per_gpu_per_sec:.4f}, "
        f"Seconds per image: {sec_per_img:.4f}, "
        f"Images per second: {img_per_gpu_per_sec * world_size:.4f}"
    )
    if rank == 0:
        num_imgs = len(os.listdir(eval_dir))
        # sanity check to make sure the number of images is correct
        logger.info(f"Final number of images: {num_imgs}")

    # restore EMA parameters
    if use_ema:
        ema_model.restore(model)

    torch.distributed.barrier()
    if rank == 0:
        metrics_dict = evaluate_FID(eval_dir, None, fid_stats_path=args.fid_stats_path)
        fid = metrics_dict["frechet_inception_distance"]
        inception_score = metrics_dict["inception_score_mean"]
        if wandb_logger is not None:
            log_dict = {
                f"eval/FID_ema={use_ema}-nimgs={num_imgs}-cfg={cfg}": fid,
                f"eval/IS_ema={use_ema}-nimgs={num_imgs}-cfg={cfg}": inception_score,
                f"eval/Img_per_sec_per_gpu_ema={use_ema}-nimgs={num_imgs}-cfg={cfg}": img_per_gpu_per_sec,
                f"eval/Sec_per_img_ema={use_ema}-nimgs={num_imgs}-cfg={cfg}": sec_per_img,
            }
            wandb_logger.update(log_dict, step=epoch * 1000)
            logger.info(f"Logged evaluation metrics: {log_dict}")

        log_str = f"Epoch {epoch}, {use_ema=}, {cfg=}, {cfg_start_interval=}, {num_imgs=}, fid={fid}, is={inception_score}"
        with open(f"{args.log_dir}/eval_summary.txt", "a") as f:
            f.write(log_str + "\n")

    # ensure evaluation is done before cleanup
    torch.distributed.barrier()

    # distributed cleanup
    if False: # not args.keep_eval_folder:
        start_time = time.perf_counter()
        # each GPU removes only its own files
        subset_files = [f"{eval_dir}/{index:06d}.png" for index in range(start_idx, end_idx)]
        for file_path in subset_files:
            try:
                os.remove(file_path)
            except FileNotFoundError:
                pass

        # ensure all processes wait here before proceeding
        torch.distributed.barrier()

        # rank 0 removes the directories if they are empty
        if rank == 0:
            if not os.listdir(eval_dir):
                os.rmdir(eval_dir)
            logger.info(f"Removed evaluation folder: {eval_dir}")
        logger.info(f"Cleanup time: {time.perf_counter() - start_time:.2f}s")

    # ensure all processes wait here before proceeding
    torch.distributed.barrier()
    torch.cuda.empty_cache()
    time_str = str(datetime.timedelta(seconds=time.perf_counter() - eval_start_time))
    logger.info(f"Total evaluation time (gen+save+cleanup): {time_str}")
    logger.info(f"Results saved in {args.log_dir}/eval_summary.txt")
    return {"fid": fid, "is": inception_score} if rank == 0 else None


@torch.inference_mode()
def evaluate_tokenizer(
    args: argparse.Namespace,
    model: torch.nn.Module,
    ema_model: torch.nn.Module,
    data_loader_val: torch.utils.data.DataLoader,
    epoch: int = 0,
    wandb_logger: WandbLogger | None = None,
    use_ema: bool = True,
):
    """
    Evaluates the tokenizer (or the reconstruction capability of the model) by:
      1. Reconstructing images
      2. Computing PSNR in PyTorch
      3. Saving reconstructed images as PNG
      4. Gathering and logging metrics (PSNR, FID, IS, etc.)
    """
    model.eval()

    eval_dir = f"{args.eval_dir}/reconstruction/epoch_{epoch:03d}_use_ema={use_ema}"
    eval_start_time = time.perf_counter()
    world_size, rank = dist.get_world_size(), dist.get_global_rank()
    per_gpu_bsz = args.eval_bsz
    n_batches = len(data_loader_val)
    device = torch.device("cuda")

    os.makedirs(eval_dir, exist_ok=True)  # risky though, there's a race condition here
    logger.info(f"Created evaluation directory: {eval_dir}")

    torch.distributed.barrier()
    torch.cuda.empty_cache()

    samples_per_gpu = per_gpu_bsz * n_batches

    if use_ema:
        logger.info("Using EMA model for evaluation.")
        ema_model.store(model)
        ema_model.copy_to(model)

    logger.info(f"Reconstructing images for evaluation, EMA={use_ema}")
    logger.info(f"World size: {world_size}, Rank: {rank}, Batches: {n_batches}, Bsz: {per_gpu_bsz}")

    recon_time, save_time, cnt = 0, 0, 0
    psnr_values_local, img_ids_local = [], []

    recon_start = time.perf_counter()

    for cur_idx, data_dict in tqdm(
        enumerate(data_loader_val), total=n_batches, desc=f"Rank{rank}", position=rank
    ):
        img_ids = data_dict["index"]
        images = data_dict["img"].to(device)

        # reconstruct images as float tensors in [0,1], shape [B, C, H, W]
        start_time = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tokens = model.tokenize(images)
            reconstructed_tensor = model.detokenize(tokens)
        recon_time += time.perf_counter() - start_time

        # count how many images we've processed so far
        batch_size = reconstructed_tensor.size(0)
        cnt += batch_size

        # --------------------------------------------------------------
        # Compute PSNR using the newly returned float tensors in [0..1]
        # --------------------------------------------------------------
        cur_psnr = compute_psnr_torch_batch(images * 0.5 + 0.5, reconstructed_tensor, data_range=1.0)
        psnr_values_local.extend(cur_psnr.cpu().tolist())
        img_ids_local.extend(img_ids.cpu().tolist())

        img_per_gpu_per_sec = cnt / recon_time if recon_time > 0 else 0
        elapsed_time = time.perf_counter() - recon_start
        eta = elapsed_time / (cur_idx + 1) * (n_batches - cur_idx - 1)
        logger.info(
            f"[{cur_idx+1}/{n_batches}] Reconstructed {cnt} images in {recon_time:.2f}s. "
            f"Running PSNR: {cur_psnr.mean().item():.4f}. "
            f"Images/sec/gpu: {img_per_gpu_per_sec:.4f}. "
            f"Sec/img: {recon_time / cnt:.4f}. "
            f"Elapsed: {str(datetime.timedelta(seconds=elapsed_time))}, "
            f"ETA: {str(datetime.timedelta(seconds=eta))}"
        )

        # --------------------------------------------------------------
        # Save the reconstructed images as PNG in [0..255]
        # Convert from [B, C, H, W] float in [0..1] to uint8 CPU for PIL
        # --------------------------------------------------------------
        start_time = time.perf_counter()
        reconstructed_uint8 = to_uint8_numpy(reconstructed_tensor)

        for i, sample_np in enumerate(reconstructed_uint8):
            global_index = img_ids[i].item()
            Image.fromarray(sample_np).save(f"{eval_dir}/{global_index:06d}.png")
        # save gt
        # gt_images = data_dict["img"]
        # gt_images = gt_images * 0.5 + 0.5
        # gt_images = (gt_images * 255.0).clamp(0, 255).to(torch.uint8)
        # gt_images = gt_images.permute(0, 2, 3, 1).cpu().numpy()
        # os.makedirs("data/imagenet/gt-image50000", exist_ok=True)
        # for i, sample_np in enumerate(gt_images):
        #     global_index = img_ids[i].item()
        # Image.fromarray(sample_np).save(f"data/imagenet/gt-image50000/{global_index:06d}.png")

        save_time += time.perf_counter() - start_time

        del reconstructed_tensor, reconstructed_uint8
        torch.cuda.empty_cache()

    # --------------------------------------------------------------
    # Synchronize across processes before collecting final metrics
    # --------------------------------------------------------------
    torch.distributed.barrier()

    recon_time_str = str(datetime.timedelta(seconds=recon_time))
    save_time_str = str(datetime.timedelta(seconds=save_time))
    img_per_gpu_per_sec = samples_per_gpu / recon_time if recon_time > 0 else 0
    sec_per_img = recon_time / samples_per_gpu if samples_per_gpu > 0 else 0

    logger.info(
        f"Reconstruction finishes. Recon time: {recon_time_str}, Save time: {save_time_str}, "
        f"Images per GPU per second: {img_per_gpu_per_sec:.4f}, "
        f"Seconds per image: {sec_per_img:.4f}"
    )

    if rank == 0:
        num_imgs = len(os.listdir(eval_dir))
        logger.info(f"Final number of images: {num_imgs}")

    # ----------------------------------------------------------------
    # 1) Convert the local PSNR list to a Tensor on device
    # 2) Use concat_all_gather(...) to gather
    # 3) On rank=0, compute final mean
    # ----------------------------------------------------------------
    psnr_values_local_tensor = torch.tensor(psnr_values_local, device=device, dtype=torch.float32)
    psnr_gathered_tensor = dist.concat_all_gather(psnr_values_local_tensor, gather_dim=0)

    if rank == 0:
        # psnr_gathered_tensor now contains the concatenated PSNR values from all ranks
        mean_psnr = psnr_gathered_tensor.mean().item()
        logger.info(f"Average PSNR (all ranks): {mean_psnr:.4f}")
    else:
        mean_psnr = 0.0

    # Restore EMA parameters
    if use_ema:
        ema_model.restore(model)

    torch.distributed.barrier()

    # Evaluate FID
    if rank == 0:
        metrics_dict = evaluate_FID(eval_dir, fid_stats_path=args.fid_stats_path)
        fid = metrics_dict["frechet_inception_distance"]
        inception_score = metrics_dict["inception_score_mean"]
        if wandb_logger is not None:
            log_dict = {
                f"eval/rFID_ema={use_ema}-nimgs={num_imgs}": fid,
                f"eval/rPSNR_ema={use_ema}-nimgs={num_imgs}": mean_psnr,
                f"eval/Img_per_sec_per_gpu_ema={use_ema}-nimgs={num_imgs}": img_per_gpu_per_sec,
                f"eval/Sec_per_img_ema={use_ema}-nimgs={num_imgs}": sec_per_img,
                f"eval/IS_ema={use_ema}-nimgs={num_imgs}": inception_score,
            }
            wandb_logger.update(log_dict, step=epoch * 1000)
            logger.info(f"Logged evaluation metrics: {log_dict}")
        log_str = f"Epoch {epoch}, {use_ema=}, {num_imgs=}, fid={fid}, psnr={mean_psnr}, is={inception_score}, img_per_gpu_per_sec={img_per_gpu_per_sec}, sec_per_img={sec_per_img}"
        with open(f"{args.log_dir}/eval_summary.txt", "a") as f:
            f.write(log_str + "\n")
    torch.distributed.barrier()

    # Cleanup if needed
    if False: #not args.keep_eval_folder:
        start_time = time.perf_counter()
        subset_files = [f"{eval_dir}/{index:06d}.png" for index in img_ids_local]
        for file_path in subset_files:
            try:
                os.remove(file_path)
            except FileNotFoundError:
                pass

        # Ensure all processes wait here before proceeding
        torch.distributed.barrier()

        # Rank 0 removes the directories if they are empty
        if rank == 0:
            if not os.listdir(eval_dir):
                os.rmdir(eval_dir)
            logger.info("Removed evaluation folders.")
        logger.info(f"Cleanup time: {time.perf_counter() - start_time:.2f}s")

    torch.distributed.barrier()
    torch.cuda.empty_cache()

    time_str = str(datetime.timedelta(seconds=time.perf_counter() - eval_start_time))
    logger.info(f"Total evaluation time: {time_str}")
    logger.info(f"Results saved in {args.log_dir}/eval_summary.txt")


@torch.inference_mode()
def compute_psnr_torch_batch(original: Tensor, recon: Tensor, data_range: float = 1.0) -> Tensor:
    """computes psnr for a batch of images using pytorch operations."""
    mse_per_sample = F.mse_loss(original, recon, reduction="none").mean(dim=[1, 2, 3])
    psnr_per_sample = 10.0 * torch.log10(data_range**2 / mse_per_sample)
    return psnr_per_sample


@torch.inference_mode()
def evaluate_FID(
    save_folder: str,
    reference_folder: str | None = None,
    prc: bool = False,
    fid_stats_path: str | None = None,
):
    logger.info(f"Calculating FID for {save_folder}...")
    metrics_dict = torch_fidelity.calculate_metrics(
        input1=save_folder,
        input2=reference_folder,
        fid_statistics_file=fid_stats_path,
        cuda=True,
        isc=True,
        fid=True,
        kid=False,
        prc=prc,
        verbose=True,
    )
    fid = metrics_dict["frechet_inception_distance"]
    inception_score = metrics_dict["inception_score_mean"]
    logger.info(f"Folder: {save_folder}")
    logger.info(f"Metrics: {metrics_dict}")
    logger.info(f"FID: {fid:.4f}, IS: {inception_score:.4f}")
    return metrics_dict

@torch.inference_mode()
def collect_tokenizer_stats(
    tokenizer: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader[dict[str, Any]],
    stats_dict_key: str,
    stats_dict_path: str = "work_dirs/stats.pkl",
    overwrite_stats: bool = False,
    chan_dim: int = 1,
):
    """
    computes global statistics over latent representations in two ways:
      1. single-digit (overall) statistics: scalar mean and std over all elements
      2. channel-wise statistics: mean and std per channel

    args:
        tokenizer: model that encodes samples into latent representations
        data_loader: yields batches containing at least "img" key
        stats_dict_key: identifier for caching
        stats_dict_path: path to cache file
        overwrite_stats: whether to recompute even if cached
        chan_dim: channel dimension (1 for [B,C,H,W], 2 for [B,seq_len,C])

    returns:
        dict with "single" and "channel" keys containing (mean, std) tuples
    """
    tokenizer.eval()

    if chan_dim not in [1, 2]:
        raise ValueError(
            f"Unsupported chan_dim value: {chan_dim}. "
            f"Supported values: 1 for [B, C, H, W], 2 for [B, seq_len, C]"
        )
    
    if not overwrite_stats and os.path.exists(stats_dict_path):
        try:
            with open(stats_dict_path, "rb") as f:
                cached_stats = pkl.load(f)
            if stats_dict_key in cached_stats:
                logger.info(f"using cached stats for tokenizer: {stats_dict_key}")
                return cached_stats[stats_dict_key]
        except Exception as e:
            logger.warning(f"failed to load cached stats: {e}")

    logger.info(f"computing fresh statistics for tokenizer: {stats_dict_key}")
    start_time = time.perf_counter()

    # statistics accumulators
    total_sum = total_sum_sq = None
    total_count = 0
    channel_sum = channel_sum_sq = None
    channel_count = 0

    metric_logger = MetricLogger(delimiter="  ", prefetch=True)
    
    for batch in metric_logger.log_every(data_loader, 20, "computing stats: "):
        samples = batch["img"]

        # encode samples - handle different tokenizer interfaces
        if hasattr(tokenizer, "encode_into_posteriors"):
            # e.g. shape: [B, 2C, H, W] or [B, seq_len, 2C]
            #########################################################
            # moments is a concatenation of mean and std, so the channel dimension is doubled
            #########################################################
            moments = tokenizer.encode_into_posteriors(samples)
            if hasattr(moments, "parameters"):
                moments = moments.parameters
        elif hasattr(tokenizer, "encode"):
            moments = tokenizer.encode(samples)
        else:
            raise AttributeError("tokenizer must have 'encode_into_posteriors' or 'encode' method")

        device, dtype = moments.device, moments.dtype

        # initialize accumulators on first batch
        if total_sum is None:
            total_sum = torch.tensor(0.0, device=device, dtype=dtype)
            total_sum_sq = torch.tensor(0.0, device=device, dtype=dtype)

        # update statistics based on channel dimension
        if chan_dim == 1:  # [B, 2C, H, W]
            num_channels = moments.size(1) // 2
            relevant_moments = moments[:, :num_channels]
            
            # overall stats
            total_sum += relevant_moments.sum()
            total_sum_sq += (relevant_moments**2).sum()
            total_count += relevant_moments.numel()

            # channel-wise stats
            if channel_sum is None:
                c = moments.size(1)
                channel_sum = torch.zeros(c, device=device, dtype=dtype)
                channel_sum_sq = torch.zeros(c, device=device, dtype=dtype)

            channel_sum += moments.sum(dim=[0, 2, 3])
            channel_sum_sq += (moments**2).sum(dim=[0, 2, 3])
            channel_count += moments.size(0) * moments.size(2) * moments.size(3)

        else:  # chan_dim == 2, [B, seq_len, C]
            num_channels = moments.size(-1) // 2
            relevant_moments = moments[..., :num_channels]
            
            # overall stats
            total_sum += relevant_moments.sum()
            total_sum_sq += (relevant_moments**2).sum()
            total_count += relevant_moments.numel()

            # channel-wise stats
            if channel_sum is None:
                c = moments.size(-1)
                channel_sum = torch.zeros(c, device=device, dtype=dtype)
                channel_sum_sq = torch.zeros(c, device=device, dtype=dtype)

            channel_sum += moments.sum(dim=[0, 1])
            channel_sum_sq += (moments**2).sum(dim=[0, 1])
            channel_count += moments.size(0) * moments.size(1)

        # periodic logging
        if total_count > 0 and total_count % 10000 == 0:
            current_mean = total_sum / total_count
            current_std = ((total_sum_sq / total_count) - current_mean**2).sqrt()
            logger.info(f"processed {total_count:,} elements | mean: {current_mean:.6f}, std: {current_std:.6f}")

    torch.distributed.barrier()

    if total_sum is None:
        logger.error("no valid batches processed")
        return {"single": (None, None), "channel": (None, None)}

    # reduce across processes if distributed
    counts = [torch.tensor(total_count, device=total_sum.device, dtype=torch.long),
              torch.tensor(channel_count, device=channel_sum.device, dtype=torch.long)]
    
    if torch.distributed.get_world_size() > 1:
        for tensor in [total_sum, total_sum_sq, channel_sum, channel_sum_sq] + counts:
            torch.distributed.all_reduce(tensor, op=ReduceOp.SUM)

    global_total_count, global_channel_count = counts[0].item(), counts[1].item()

    # compute final statistics
    def compute_stats(sum_val, sum_sq_val, count):
        if count > 0:
            mean = sum_val / count
            std = ((sum_sq_val / count) - mean**2).sqrt()
            return mean, std
        return None, None

    global_mean_single, global_std_single = compute_stats(total_sum, total_sum_sq, global_total_count)
    global_mean_channel, global_std_channel = compute_stats(channel_sum, channel_sum_sq, global_channel_count)

    global_stats = {
        "single": (global_mean_single, global_std_single),
        "channel": (global_mean_channel, global_std_channel),
    }

    # log results
    computation_time = str(datetime.timedelta(seconds=int(time.perf_counter() - start_time)))
    logger.info(f"statistics computation time: {computation_time}")
    
    if global_mean_single is not None:
        logger.info(f"global stats | mean: {global_mean_single:.6f}, std: {global_std_single:.6f}")
        logger.info(f"channel stats | mean avg: {global_mean_channel[:num_channels].mean():.6f}, "
                   f"std avg: {global_std_channel[:num_channels].mean():.6f}")

    # cache results (main process only)
    if dist.is_main_process():
        try:
            cached_stats = {}
            if os.path.exists(stats_dict_path):
                with open(stats_dict_path, "rb") as f:
                    cached_stats = pkl.load(f)
            else:
                os.makedirs(os.path.dirname(stats_dict_path), exist_ok=True)

            cached_stats[stats_dict_key] = global_stats
            with open(stats_dict_path, "wb") as f:
                pkl.dump(cached_stats, f)
            logger.info(f"cached statistics to {stats_dict_path}")
        except Exception as e:
            logger.error(f"failed to cache statistics: {e}")

    return global_stats

from models.detok import DeTok
@torch.inference_mode()
def precompute_encoding(
    args: argparse.Namespace,
    model: DeTok,#torch.nn.Module,
    ema_model: torch.nn.Module,
    dataloader_train: torch.utils.data.DataLoader,
    epoch: int = 0,
    wandb_logger: WandbLogger | None = None,
    use_ema: bool = True,
):
    """
    Evaluates the tokenizer (or the reconstruction capability of the model) by:
      1. Reconstructing images
      2. Computing PSNR in PyTorch
      3. Saving reconstructed images as PNG
      4. Gathering and logging metrics (PSNR, FID, IS, etc.)
    """
    model.eval()

    per_gpu_bsz = args.eval_bsz
    n_batches = len(dataloader_train)
    device = torch.device("cuda")

    torch.cuda.empty_cache()

    samples_per_gpu = per_gpu_bsz * n_batches

    if use_ema:
        logger.info("Using EMA model for evaluation.")
        ema_model.store(model)
        ema_model.copy_to(model)


    ids = []
    means = []
    stds = []
    ys = []
    for cur_idx, data_dict in tqdm(
        enumerate(dataloader_train), total=n_batches, 
    ):
        tmeans = []
        tstds = []
        label = data_dict["label"]
        for key in ["img", "img_aug"]:
            images = data_dict[key].to(device)
            
            # reconstruct images as float tensors in [0,1], shape [B, C, H, W]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                postorier = model.encode_into_posteriors(images)
                mean, std = postorier.mean, postorier.std
            tmeans.append(mean)
            tstds.append(std)
        # count how many images we've processed so far
        mean = torch.stack(tmeans, dim=1)
        # print(mean.mean(dim=0), mean.std(dim=0))
        std = torch.stack(tstds, dim=1)
        means.append(mean.cpu())
        stds.append(std.cpu())
        ys.append(label)
        torch.cuda.empty_cache()

    mean = torch.concat(means, dim=0)
    std = torch.concat(stds, dim=0)
    y = torch.concat(ys, dim=0)
    # --------------------------------------------------------------
    # Synchronize across processes before collecting final metrics
    # --------------------------------------------------------------

    # Restore EMA parameters
    if use_ema:
        ema_model.restore(model)


    torch.cuda.empty_cache()
    return mean, std, y


from models.detok import DeTok
@torch.inference_mode()
def precompute_encoding_flowtok(
    args: argparse.Namespace,
    model: DeTok,#torch.nn.Module,
    ema_model: torch.nn.Module,
    dataloader_train: torch.utils.data.DataLoader,
    epoch: int = 0,
    wandb_logger: WandbLogger | None = None,
    use_ema: bool = True,
):
    """
    Evaluates the tokenizer (or the reconstruction capability of the model) by:
      1. Reconstructing images
      2. Computing PSNR in PyTorch
      3. Saving reconstructed images as PNG
      4. Gathering and logging metrics (PSNR, FID, IS, etc.)
    """
    model.eval()

    per_gpu_bsz = args.eval_bsz
    n_batches = len(dataloader_train)
    device = torch.device("cuda")

    torch.cuda.empty_cache()

    samples_per_gpu = per_gpu_bsz * n_batches

    if use_ema:
        logger.info("Using EMA model for evaluation.")
        ema_model.store(model)
        ema_model.copy_to(model)


    ids = []
    means = []
    stds = []
    ys = []
    for cur_idx, data_dict in tqdm(
        enumerate(dataloader_train), total=n_batches, 
    ):
        tmeans = []
        tstds = []
        label = data_dict["label"]
        for key in ["img", "img_aug"]:
            images = data_dict[key].to(device)
            
            # reconstruct images as float tensors in [0,1], shape [B, C, H, W]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                mean = model.tokenize(images)
            tmeans.append(mean)
        # count how many images we've processed so far
        mean = torch.stack(tmeans, dim=1)
        means.append(mean.cpu())
        ys.append(label)
        torch.cuda.empty_cache()

    mean = torch.concat(means, dim=0)
    y = torch.concat(ys, dim=0)
    # --------------------------------------------------------------
    # Synchronize across processes before collecting final metrics
    # --------------------------------------------------------------

    # Restore EMA parameters
    if use_ema:
        ema_model.restore(model)


    torch.cuda.empty_cache()
    return mean, y
