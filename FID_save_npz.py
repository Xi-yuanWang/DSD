import numpy as np
from PIL import Image
from tqdm import tqdm
def create_npz_from_sample_folder(sample_dir, num=50_000):
    """
    Builds a single .npz file from a folder of .png samples.
    """
    samples = np.zeros((num, 256, 256, 3), dtype=np.uint8)
    for i in tqdm(range(num), desc="Building .npz file from samples"):
        sample_pil = Image.open(f"{sample_dir}/{i:06d}.png")
        sample_np = np.asarray(sample_pil).astype(np.uint8)
        samples[i] = sample_np
        del sample_pil, sample_np
    samples = np.ascontiguousarray(samples)
    npz_path = f"{sample_dir}/A_summary.npz"
    np.savez(npz_path, arr_0=samples)
    print(f"Saved .npz file to {npz_path} [shape={samples.shape}].")
    return npz_path
if __name__ == "__main__":
    create_npz_from_sample_folder("work_dirs/1dtok/cov5_dino61Bft/eval/epoch_007_use_ema=True-cfg=6.09-csi=0.3-n=50000/")