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
    create_contrast_train_dataloader,
    create_val_dataloader,
    create_vis_dataloader,
)
from utils.misc import ckpt_resume, save_checkpoint
from utils.train_utils import evaluate_flowtok, setup, train_one_epoch_flowtok, visualize_tokenizer, visualize_flowtok, evaluate_tokenizer

# performance optimizations
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False

logger = logging.getLogger("DeTok")


def main(args: argparse.Namespace) -> int:
    global logger
    wandb_logger = setup(args)

    # initialize data loaders
    data_loader_train = create_contrast_train_dataloader(args)
    data_loader_val = create_val_dataloader(args)
    data_loader_vis = create_vis_dataloader(args)
    vis_iterator = iter(data_loader_vis)
    vis_base = next(vis_iterator)
    visgen_base = next(iter(data_loader_train))

    # initialize models and optimizers
    model, ema_model = create_reconstruction_model(args)

    optimizer, loss_scaler = create_optimizer_and_scaler(args, model)
    loss_fn = create_loss_module(args)
    discriminator_optimizer, discriminator_loss_scaler = create_optimizer_and_scaler(args, loss_fn, is_discriminator=True)

    # resume from checkpoint if needed
    ckpt_resume(
        args, model, optimizer, loss_scaler, ema_model,
        loss_fn, discriminator_optimizer, discriminator_loss_scaler
    )
    if args.train_decoder_only:
        with torch.no_grad():
            ema_model.copy_to(model)
        model.freeze_everything_but_decoder()
    
    from transformers import AutoModel
    dinov3_model = AutoModel.from_pretrained(args.dino_path).cuda()
    for p in dinov3_model.parameters():
        p.requires_grad_(False)
    dinov3_model = torch.compile(dinov3_model)

    # setup distributed training
    if distributed.is_enabled():
        model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)# , static_graph=True)
        loss_fn = torch.nn.parallel.DistributedDataParallel(loss_fn, find_unused_parameters=True)

    # get models without DDP wrapper
    model_wo_ddp = model.module if hasattr(model, "module") else model
    loss_module_wo_ddp = loss_fn.module if hasattr(loss_fn, "module") else loss_fn

    # evaluation-only mode
    if args.evaluate_recon:
        evaluate_tokenizer(args, model_wo_ddp, ema_model, data_loader_val, epoch=args.start_epoch, use_ema=True)
        exit()

    if args.evaluate:
        evaluate_flowtok(
                    args, model_wo_ddp, ema_model, args.start_epoch, wandb_logger, use_ema=True, cfg=args.cfg, cfg_start_interval=args.cfg_start_interval, num_images=args.num_images
                )
        exit()
    if args.evaluate_opt:
        import utils.distributed as dist
        import optuna
        rank = dist.get_global_rank()
        if rank == 0:
            stu = optuna.create_study(storage=f"sqlite:///{args.eval_dir}/epoch_{args.start_epoch:03d}_use_ema={True}-n={args.num_images}.db", study_name="FIDmin", direction="minimize", load_if_exists=True)
        while True:
            if rank == 0:
                trial = stu.ask()
                cfg = trial.suggest_float("cfg", 0.99, 15, step=0.1)
                cfg_start_interval = trial.suggest_float("cfg_start_interval", -0.01, 0.9, step=0.01)
                plist = [cfg, cfg_start_interval]
            else:
                plist = [None, None]
            torch.distributed.broadcast_object_list(plist, src=0)
            cfg, cfg_start_interval = plist[0], plist[1]
            print(f"=={rank}==cfg, csi", cfg, cfg_start_interval)
            ret = evaluate_flowtok(
                    args, model_wo_ddp, ema_model, args.start_epoch, wandb_logger, use_ema=True, cfg=cfg, cfg_start_interval=cfg_start_interval, num_images=args.num_images
                )

            if rank == 0:
                value = [float(ret["fid"])]                
                # Validate the trial argument.
                from optuna.trial import TrialState
                frozen_trial = stu._storage.get_trial(trial._trial_id)
                stu.sampler.after_trial(stu, frozen_trial, TrialState.COMPLETE, value)
                stu._storage.set_trial_state_values(frozen_trial._trial_id, TrialState.COMPLETE, value)
                stu._log_completed_trial(value, trial.number, trial.params)         
        exit()

    # initial visualization
    if args.vis_only:
        visualize_flowtok(args, model_wo_ddp, ema_model, visgen_base, 0)
        return 0
    else:
        visualize_tokenizer(args, model_wo_ddp, ema_model, vis_base, args.start_epoch)

    # training loop
    logger.info(f"Start training from {args.start_epoch} to {args.epochs}")
    start_time = time.time()

    for epoch in range(args.start_epoch, args.epochs):
        data_loader_train.sampler.set_epoch(epoch)
        train_one_epoch_flowtok(
            args, model, data_loader_train, optimizer, loss_scaler, wandb_logger, epoch,
            ema_model, loss_fn, discriminator_optimizer, discriminator_loss_scaler, dinov3_model
        )

        # progress logging
        elapsed_t = time.time() - start_time + args.last_elapsed_time
        eta = elapsed_t / (epoch + 1) * (args.epochs - epoch - 1)
        logger.info(
            f"[{epoch}/{args.epochs}] "
            f"Accumulated elapsed time: {str(datetime.timedelta(seconds=int(elapsed_t)))}, "
            f"ETA: {str(datetime.timedelta(seconds=int(eta)))}"
        )

        # checkpointing
        should_save = (
            (epoch + 1) % args.save_freq == 0  # save every n epochs
            or (epoch + 1) == args.epochs  # save at the end of training
        )

        if should_save:
            save_checkpoint(
                args, epoch, model_wo_ddp, optimizer, loss_scaler, ema_model, elapsed_t,
                loss_module_wo_ddp, discriminator_optimizer, discriminator_loss_scaler
            )
            torch.distributed.barrier()

        # periodic visualization
        if (epoch + 1) % args.vis_freq == 0:
            visualize_tokenizer(args, model_wo_ddp, ema_model, vis_base, epoch) # ema_model
            visualize_flowtok(args, model_wo_ddp, ema_model, visgen_base, epoch) # ema_model

        # online evaluation
        if (args.online_eval and (epoch + 1) % args.eval_freq == 0 and (epoch + 1) != args.epochs):
            torch.cuda.empty_cache()
            for use_ema in [True]:
                evaluate_flowtok(
                    args, model_wo_ddp, ema_model, epoch + 1, wandb_logger, use_ema, cfg=args.cfg, cfg_start_interval=args.cfg_start_interval, num_images=args.num_images 
                )

    # final evaluation
    total_time = int(time.time() - start_time + args.last_elapsed_time)
    logger.info(f"Training time {str(datetime.timedelta(seconds=total_time))}")

    for use_ema in [True]:
        evaluate_tokenizer(args, model_wo_ddp, ema_model, data_loader_val, args.epochs, wandb_logger, use_ema)

    return 0


def get_args_parser():
    parser = argparse.ArgumentParser("Reconstruction model training", add_help=False)

    parser.add_argument("--cons_type", type=str, default="x1x2")

    # basic training parameters
    parser.add_argument("--start_epoch", default=0, type=int)
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument("--batch_size", default=64, type=int, help="Batch size per GPU for training")

    parser.add_argument("--cfg", default=1.0, type=float, help="cfg in generation")
    parser.add_argument("--cfg_start_interval", default=0.1, type=float, help="time to start apply cfg")
    parser.add_argument("--force_class_of_interest", action="store_true", help="setting in generation")

    # model parameters
    parser.add_argument("--model", default="detok_BB", type=str)
    parser.add_argument("--m_align", default=0.0, type=float)
    parser.add_argument("--align_layers", default=6, type=int)
    parser.add_argument("--align_startlayer", default=2, type=int)
    parser.add_argument("--head_layer", default=0, type=int)
    parser.add_argument("--use_znorm", action="store_true")
    parser.add_argument("--token_channels", default=16, type=int)
    parser.add_argument("--img_size", default=256, type=int)
    parser.add_argument("--patch_size", default=16, type=int)
    parser.add_argument("--extra_tokens", default=8, type=int)

    parser.add_argument("--mask_ratio", default=0.0, type=float)
    parser.add_argument("--noise_ratio", default=0.0, type=float)
    parser.add_argument("--use_additive_noise", action="store_true")
    parser.add_argument("--separate_forward", action="store_true")


    parser.add_argument("--max_alpha", default=0.99, type=float, help="noise standard deviation for training")
    parser.add_argument("--use_aug", action="store_true")
    parser.add_argument("--no_load_ckpt", action="store_true")
    parser.add_argument("--train_decoder_only", action="store_true")
    parser.add_argument("--no_freeze_enc_head", action="store_true")
    parser.add_argument("--no_ln_contrast", action="store_true")
    parser.add_argument("--vis_only", action="store_true")

    # loss parameters
    parser.add_argument("--perceptual_loss", type=str, default="lpips-convnext_s-1.0-0.1")
    parser.add_argument("--perceptual_weight", default=1.0, type=float)
    parser.add_argument("--diff_weight", default=1.0, type=float)
    parser.add_argument("--diff_leak", default=0.001, type=float)
    parser.add_argument("--denoise_weight", default=1.0, type=float)
    parser.add_argument("--denoise_leak", default=0.001, type=float)
    parser.add_argument("--logvar_init", default=0.0, type=float)
    parser.add_argument("--discriminator_start_epoch", default=20, type=int)
    parser.add_argument("--discriminator_weight", default=0.5, type=float)
    parser.add_argument("--d_loss_weight", default=1.0, type=float)
    parser.add_argument("--kl_loss_weight", default=1e-6, type=float)
    parser.add_argument("--reconstruction_weight", default=1e-6, type=float)
    parser.add_argument("--cov_weight", default=1.0, type=float)
    parser.add_argument("--cls_weight", default=0.1, type=float, help="weight of classification loss")
    parser.add_argument("--byol_weight", default=1.0, type=float)
    parser.add_argument("--diffbyol_weight", default=1.0, type=float)
    parser.add_argument("--diff_img_ratio", default=1.0, type=float)
    parser.add_argument("--align1_weight", default=1.0, type=float)
    parser.add_argument("--align2_weight", default=1.0, type=float)
    parser.add_argument("--align3_weight", default=1.0, type=float)
    parser.add_argument("--cos_weight", default=1.0, type=float)
    parser.add_argument("--log_weight", default=1.0, type=float)
    parser.add_argument("--nonoise_weight", default=1.0, type=float)

    # logging parameters
    parser.add_argument("--output_dir", default="./work_dirs")
    parser.add_argument("--print_freq", type=int, default=100)
    parser.add_argument("--eval_freq", type=int, default=5)
    parser.add_argument("--vis_freq", type=int, default=5)
    parser.add_argument("--save_freq", type=int, default=1)
    parser.add_argument("--last_elapsed_time", type=float, default=0.0)

    # checkpoint parameters
    parser.add_argument("--auto_resume", action="store_true")
    parser.add_argument("--resume_from", default=None, help="resume model weights and optimizer state")
    parser.add_argument("--load_from", type=str, default=None, help="load from pretrained model")
    parser.add_argument("--keep_n_ckpts", default=100, type=int, help="keep the last n checkpoints")
    parser.add_argument("--milestone_interval", default=100, type=int, help="keep checkpoints every n epochs")


    # evaluation parameters
    parser.add_argument("--num_images", default=50000, type=int, help="Number of images to evaluate on")
    parser.add_argument("--online_eval", action="store_true")
    parser.add_argument("--fid_stats_path", type=str, default="data/fid_stats/val_fid_statistics_file.npz")
    parser.add_argument("--keep_eval_folder", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--evaluate_opt", action="store_true")
    parser.add_argument("--evaluate_recon", action="store_true")
    parser.add_argument("--eval_bsz", type=int, default=1024)

    # optimization parameters
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--blr", type=float, default=1e-4)
    parser.add_argument("--min_lr", type=float, default=0.0)
    parser.add_argument("--lr_sched", type=str, default="cosine", choices=["constant", "cosine"])
    parser.add_argument("--warmup_rate", type=float, default=0.25)
    parser.add_argument("--ema_rate", default=0.999, type=float)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--allwd", action="store_true")
    parser.add_argument("--grad_clip", type=float, default=3.0)
    parser.add_argument("--grad_checkpointing", action="store_true", help="Use gradient checkpointing")
    parser.add_argument("--beta1", type=float, default=0.9, help="Beta1 for AdamW optimizer")
    parser.add_argument("--beta2", type=float, default=0.95, help="Beta2 for AdamW optimizer")

    # dataset parameters
    parser.add_argument("--use_cached_tokens", action="store_true")
    parser.add_argument("--data_path", default="./data/imagenet/train", type=str)
    parser.add_argument("--dino_path", default="dinov3-vitb16-pretrain-lvd1689m/", type=str)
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
