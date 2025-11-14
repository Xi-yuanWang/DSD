'''
hf download facebook/dinov2-base --local-dir ./dinov2-base

hf download --token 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 facebook/dinov3-vitb16-pretrain-lvd1689m --local-dir ./dinov3-vitb16-pretrain-lvd1689m
hf download --token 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 facebook/dinov3-vitl16-pretrain-lvd1689m --local-dir ./dinov3-vitl16-pretrain-lvd1689m
hf download --token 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 facebook/dinov3-vits16plus-pretrain-lvd1689m --local-dir ./dinov3-vits16plus-pretrain-lvd1689m
facebook/dinov3-convnext-small-pretrain-lvd1689m
facebook/dinov3-convnext-tiny-pretrain-lvd1689m
hf download --token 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 facebook/dinov3-convnext-tiny-pretrain-lvd1689m --local-dir ./dinov3-convnext-tiny-pretrain-lvd1689m
One also adds a [CLS] token to the beginning of a sequence to use it for classification tasks. One also adds absolute position embeddings before feeding the sequence to the layers of the Transformer encoder.
'''
from transformers import pipeline
from transformers.image_utils import load_image
from transformers import AutoImageProcessor, AutoModel
from PIL import Image
import requests
from torchvision import transforms
from moco_augmentation import TwoCropsTransform
from utils.loader import ListDataset
import torch

import torch
from transformers import AutoImageProcessor, AutoModel
from transformers.image_utils import load_image
import torchvision
from torchvision.transforms import v2

def make_transform(resize_size: int = 256):
    to_tensor = v2.ToImage()
    resize = v2.Resize((resize_size, resize_size), antialias=True)
    to_float = v2.ToDtype(torch.float32, scale=True)
    normalize = v2.Normalize(
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    )
    return v2.Compose([to_tensor, resize, to_float, normalize])

url = "/data/imagenet/train/n10565667/n10565667_10033.JPEG"
image = load_image(url)

pretrained_model_name = "./dinov3-vits16plus-pretrain-lvd1689m"
processor = AutoImageProcessor.from_pretrained(pretrained_model_name)
model = AutoModel.from_pretrained(
    pretrained_model_name, 
    device_map="auto", 
)

'''
inputs = processor(images=image, return_tensors="pt").to(model.device)
print(inputs, inputs["pixel_values"].shape)
with torch.inference_mode():
    outputs = model(**inputs)
'''
inputs = make_transform()(image).to(model.device)
with torch.no_grad():
    outputs = model(inputs.unsqueeze(0))


    print(outputs.pooler_output.shape, outputs.last_hidden_state.shape)

    z = outputs.last_hidden_state.flatten(0, -2)
    z -= z.mean(dim=0)
    z /= z.std(dim=0)

    z *= (z.shape[0]**-0.5)

    print(z.T @ z)

    # print(outputs.last_hidden_state.mean(dim=-2), outputs.last_hidden_state.std(dim=-2))
    # dinov3: embeddings = torch.cat([cls_token, register_tokens, patch_embeddings], dim=1)
    #pooled_output = 
    #print("Pooled output shape:", pooled_output.shape)