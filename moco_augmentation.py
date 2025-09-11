'''
modified from moco-v3
'''
from torchvision.transforms import RandomResizedCrop, RandomApply, ColorJitter, RandomGrayscale, RandomHorizontalFlip, Compose, RandomChoice
from PIL import Image, ImageFilter, ImageOps
import math
import random
import torchvision.transforms.functional as tf


class TwoCropsTransform:
    """Take two transform of one image"""

    def __init__(self, base_transform1, base_transform2):
        self.base_transform1 = base_transform1
        self.base_transform2 = base_transform2

    def __call__(self, x):
        im1 = self.base_transform1(x)
        im2 = self.base_transform2(x)
        return im1, im2


class GaussianBlur(object):
    """Gaussian blur augmentation from SimCLR: https://arxiv.org/abs/2002.05709"""

    def __init__(self, sigma=[.1, 2.]):
        self.sigma = sigma

    def __call__(self, x):
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        x = x.filter(ImageFilter.GaussianBlur(radius=sigma))
        return x


class Solarize(object):
    """Solarize augmentation from BYOL: https://arxiv.org/abs/2006.07733"""

    def __call__(self, x):
        return ImageOps.solarize(x)

def moco_aug(imgsize, atype: int=1):
    if atype == 1:
        # moco augment 1
        ret = [
            RandomResizedCrop(imgsize, scale=(0.08, 1.)),
            RandomApply([
                ColorJitter(0.4, 0.4, 0.2, 0.1)  # not strengthened
            ], p=0.8),
            RandomGrayscale(p=0.2),
            RandomApply([GaussianBlur([.1, 2.])], p=1.0),
            RandomHorizontalFlip()
        ]
    elif atype == 2:
        # moco augment 2
        ret = [
            RandomResizedCrop(imgsize, scale=(0.08, 1.)),
            RandomApply([
                ColorJitter(0.4, 0.4, 0.2, 0.1)  # not strengthened
            ], p=0.8),
            RandomGrayscale(p=0.2),
            RandomApply([GaussianBlur([.1, 2.])], p=0.1),
            RandomApply([Solarize()], p=0.2),
            RandomHorizontalFlip(),
        ]
    else:
        # randomly augment 1 or 2.
        ret = [
            RandomChoice([Compose(moco_aug(imgsize, atype=1)), Compose(moco_aug(imgsize, atype=2))])
        ]
    return ret

