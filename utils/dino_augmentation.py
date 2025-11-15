from torchvision.transforms import v2
import torch
class GaussianBlur(v2.RandomApply):
    """
    Apply Gaussian Blur to the PIL image.
    """

    def __init__(self, *, p: float = 0.5, radius_min: float = 0.1, radius_max: float = 2.0):
        # NOTE: torchvision is applying 1 - probability to return the original image
        keep_p = 1 - p
        transform = v2.GaussianBlur(kernel_size=9, sigma=(radius_min, radius_max))
        super().__init__(transforms=[transform], p=keep_p)

color_jittering = v2.Compose(
            [
                v2.RandomApply([v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.2, hue=0.1)], p=0.8,),
                v2.RandomGrayscale(p=0.2),
            ]
        )

global_transfo1_extra = GaussianBlur(p=1.0)

global_transfo2_extra = v2.Compose(
            [
                GaussianBlur(p=0.1),
                v2.RandomSolarize(threshold=0.5, p=0.2),
            ]
        )

local_transfo_extra = GaussianBlur(p=0.5)

normalize = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
            ]
        )

crop1 = v2.RandomResizedCrop(
                    256,
                    scale=(0.8, 1.0),
                    ratio=(0.95, 1.05), # avoid distort h/w
                    interpolation=v2.InterpolationMode.BICUBIC,
                    antialias=True
                )

crop2 = v2.RandomResizedCrop(
                    256,
                    scale=(0.7, 1.0),
                    interpolation=v2.InterpolationMode.BICUBIC,
                )

from functools import partial
DinoCrop = v2.Compose([
    crop1,
    partial(torch.clamp, min=0., max=1.),
])
DinoAug = v2.Compose([
    # crop2,
    partial(torch.clamp, min=0., max=1.),
    color_jittering, # need input in [0, 1] strictly, produce nan otherwise.
    local_transfo_extra
    ])