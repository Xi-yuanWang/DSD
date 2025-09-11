CUDA_VISIBLE_DEVICES=7 nohup python precompute.py --batch_size 128 --model detok_BB --load_from work_dirs/contrast/contrast_debug/checkpoints/epoch_0003.pth --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data1/prune/imagenet/train >  detok.contrast.precompute.out &


CUDA_VISIBLE_DEVICES=0 python precompute.py --batch_size 128 --model vavae --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data1/prune/imagenet/train >  vavae.out &
CUDA_VISIBLE_DEVICES=1 python precompute.py --batch_size 128 --model sdvae  --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data1/prune/imagenet/train >  sdvae.out &
wait
CUDA_VISIBLE_DEVICES=1 python precompute.py --batch_size 128 --model marvae  --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data1/prune/imagenet/train >  marvae.out &
CUDA_VISIBLE_DEVICES=0 python precompute.py --batch_size 128 --model eqvae  --gamma 0.0 --mask_ratio 0.0 --blr 5e-5 --data_path /data1/prune/imagenet/train >  eqvae.out &
wait