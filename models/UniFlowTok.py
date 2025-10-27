import logging
import random
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from torch import Tensor
import torch.utils.checkpoint

from models.model_utils import SIZE_DICT

from .autoencoder import DiagonalGaussianDistribution

from random import choice

logger = logging.getLogger("FlowTok")


# ================================
# Utility Functions
# ================================

def _to_tensor(x):
    return x.clone().detach() if isinstance(x, torch.Tensor) else torch.tensor(x)

def rotate_half(x: Tensor) -> Tensor:
    """rotate half of the input tensor for rotary position embedding."""
    x = rearrange(x, "... (d r) -> ... d r", r=2)
    x1, x2 = x.unbind(dim=-1)
    x = torch.stack((-x2, x1), dim=-1)
    return rearrange(x, "... d r -> ... (d r)")


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    """apply rotary position embedding to input tensor."""
    freqs_cos, freqs_sin = freqs_cis.unsqueeze(1).chunk(2, dim=-1)
    return x * freqs_cos + rotate_half(x) * freqs_sin


def get_rope_tensor(
    dim: int, seq_h: int, seq_w: int, max_freq: float = 7.0, min_freq: float = 7e-4, extra_token: int=0
) -> Tensor:
    """generate rotary position embedding tensor for 2D sequences."""
    freqs_1d = max_freq * (max_freq / min_freq) ** torch.linspace(0, -1, dim // 4)
    freqs_1d = torch.cat([freqs_1d, freqs_1d])
    freqs_2d = torch.zeros(2, dim)
    freqs_2d[0, : dim // 2] = freqs_1d
    freqs_2d[1, -dim // 2 :] = freqs_1d
    freqs_2d = freqs_2d * 2 * torch.pi
    coord_x = torch.linspace(0, 1, seq_h)
    coord_y = torch.linspace(0, 1, seq_w)
    coords_all = torch.cartesian_prod(coord_x, coord_y)
    if extra_token > 0:
        # extra_h = int(extra_token**0.5 + 0.01)
        extra_h = 1
        extra_w = extra_token // extra_h
        # extra_x = torch.linspace(1/(extra_h + 1), extra_h/(extra_h+1), extra_h)
        # extra_y = torch.linspace(1/(extra_w + 1), extra_w/(extra_w+1), extra_w)
        extra_x = torch.linspace(0.5, 0.5, extra_h)
        extra_y = torch.linspace(0.5, 0.5, extra_w)
        extra_all = torch.cartesian_prod(extra_x, extra_y)
        coords_all = torch.concat((coords_all, extra_all), dim=0)
    angle = coords_all @ freqs_2d
    rope_tensor = torch.cat([angle.cos(), angle.sin()], dim=-1)
    return rope_tensor

# ================================
# Neural Network Components
# ================================

class AlignCrop(nn.Module):
    def __init__(self, tar_size: int):
        super().__init__()
        self.tar_size = tar_size
    
    def forward(self, x):
        return x[:, :, :self.tar_size]


class SwiGLUFFN(nn.Module):
    """Swish-Gated Linear Unit Feed-Forward Network."""

    def __init__(self, in_features: int, hidden_features: int = None, out_features: int = None):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.w12 = nn.Linear(in_features, 2 * hidden_features)
        self.w3 = nn.Linear(hidden_features, out_features)

    def forward(self, x: Tensor) -> Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class Attention(nn.Module):
    """multi-head attention with rotary position embedding."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        assert dim % num_heads == 0, f"dim % num_heads !=0, got {dim} and {num_heads}"
        self.head_dim = dim // num_heads
        self.num_heads = num_heads
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor, rope: Tensor) -> Tensor:
        bsz, n_ctx, ch = x.shape
        qkv = self.qkv(x)
        q, k, v = rearrange(qkv, "b n (qkv h d) -> qkv b h n d", qkv=3, h=self.num_heads).unbind(0)
        q, k = apply_rotary_emb(q, rope), apply_rotary_emb(k, rope)
        x = F.scaled_dot_product_attention(q, k, v)
        return self.proj(x.transpose(1, 2).reshape(bsz, n_ctx, ch))


class Block(nn.Module):
    """transformer block with attention and feed-forward layers."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    ) -> None:
        super().__init__()
        self.norm1, self.norm2 = norm_layer(dim), norm_layer(dim)
        self.attn = Attention(dim, num_heads)
        self.mlp = SwiGLUFFN(dim, int(2 / 3 * dim * mlp_ratio))

    @torch.compile
    def forward(self, x: Tensor, rope: Tensor = None) -> Tensor:
        x = x + self.attn(self.norm1(x), rope=rope)
        x = x + self.mlp(self.norm2(x))
        return x

def modulate(x, shift=None, scale=None):
    if shift is None and scale is None:
        return x
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

class DiTBlock(nn.Module):
    """transformer block with attention and feed-forward layers."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    ) -> None:
        super().__init__()
        self.norm1, self.norm2 = norm_layer(dim), norm_layer(dim)
        self.attn = Attention(dim, num_heads)
        self.mlp = SwiGLUFFN(dim, int(2 / 3 * dim * mlp_ratio))
        self.affinelayer = nn.Sequential(nn.LayerNorm(dim), nn.SiLU(inplace=True), nn.Linear(dim, 6*dim))
        nn.init.zeros_(self.affinelayer[-1].weight)
        nn.init.zeros_(self.affinelayer[-1].bias)

    @torch.compile
    def forward(self, x: Tensor, rope: Tensor, cond: Tensor) -> Tensor:
        s1, o1, l1, s2, o2, l2 = self.affinelayer(cond).chunk(6, dim=-1)
        x = x + (1 + l1.unsqueeze(1)) * self.attn(modulate(self.norm1(x), s1, o1), rope=rope)
        x = x + (1 + l2.unsqueeze(1)) * self.mlp(modulate(self.norm2(x), s2, o2))
        return x


class ModulatedLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        norm_layer=partial(nn.LayerNorm, eps=1e-6),
    ) -> None:
        super().__init__()
        self.norm = norm_layer(in_features)
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.adaLN_modulation = nn.Sequential(nn.LayerNorm(in_features), nn.SiLU(inplace=True), nn.Linear(in_features, 2 * in_features, bias=bias))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)

    def forward(self, x: Tensor, condition: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(condition).chunk(2, dim=-1)
        x = modulate(self.norm(x), shift, scale)
        x = self.linear(x)
        return x

@torch.compile
def btloss(x: Tensor, y: Tensor, neg_weight: float=10.):
    EPS = 1e-5
    x = x.flatten(0, -2)
    y = y.flatten(0, -2)
    # x = (x - x.mean(dim=0))/(x.std(dim=0) + EPS)
    # y = (y - y.mean(dim=0))/(y.std(dim=0) + EPS)
    # return (1 - F.cosine_similarity(x, y, dim=-1).mean())
    B, D = x.shape[0], x.shape[1]
    cov = ((B**-0.5) * x.T) @ ((B**-0.5) * y)
    diagcov = torch.diagonal(cov)
    nondiagcov = cov.flatten()[1:].reshape(D-1, D+1)[:, :-1]
    return (1-diagcov).square().mean() + neg_weight * 0.5 * (D**0.5) * (nondiagcov.square().mean())# + 0.1 * (1 - F.cosine_similarity(x, y, dim=-1).mean())

# modified from vavae
def vfloss(x: Tensor, y: Tensor, cos_margin: float=0.4, distmat_margin: float=0.05):
    z_norm = F.normalize(x, dim=-1)
    aux_feature_norm = F.normalize(y, dim=-1)
    z_cos_sim = z_norm @ z_norm.transpose(1, 2)
    aux_feature_cos_sim = aux_feature_norm @ aux_feature_norm.transpose(1, 2)
    diff = torch.abs(z_cos_sim - aux_feature_cos_sim)
    vf_loss_1 = F.relu(diff-distmat_margin).mean()
    vf_loss_2 = F.relu(1 - cos_margin - F.cosine_similarity(z_norm, aux_feature_norm, dim=-1)).mean()
    vf_loss = vf_loss_1 + vf_loss_2
    return vf_loss
# ================================
# Encoder and Decoder
# ================================


class UniTok(nn.Module):
    """vision Transformer encoder with masked autoencoding capability."""

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        model_size: str = "base",
        num_class: int = 1000,
        token_channels: int = 16,
        extra_tokens: int = 8,
        m_align: float = 0.,
        align_width: bool=768,
        align_layers: int=4,
        align_startlayer: int = 0,
        head_layers: int = 1,
        anchor_tokens: int = 4,
    ) -> None:
        super().__init__()
        self.align_startlayer = align_startlayer
        self.align_layers = align_layers
        self.m_align = m_align
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = self.img_size // self.patch_size
        self.seq_len = self.grid_size**2
        self.model_size = model_size
        self.token_channels = token_channels
        self.num_class = num_class

        size_dict = SIZE_DICT[self.model_size]
        num_layers, num_heads, width = size_dict["layers"], size_dict["heads"], size_dict["width"]
        self.width = width
        self.num_layers = num_layers

        self.extra_tokens = extra_tokens
        self.extra_token_emb = nn.Parameter((width**-0.5) * torch.randn(extra_tokens, width), requires_grad=True)
        nn.init.orthogonal_(self.extra_token_emb)

        self.anchor_tokens = anchor_tokens
        self.anchor_token_emb = nn.Parameter((width**-0.5) * torch.randn(anchor_tokens, width), requires_grad=True)
        nn.init.orthogonal_(self.anchor_token_emb)

        self.seq_token_emb = nn.Parameter(torch.zeros(self.seq_len, width), requires_grad=True) #zero init is better
        # nn.Buffer(torch.zeros(self.seq_len, width), persistent=False)
        # trainable is better

        self.mask_emb = nn.Parameter(torch.zeros(1, width), requires_grad=True)
        self.encode_emb = nn.Parameter(torch.zeros(1, width), requires_grad=True)
        self.decode_emb = nn.Parameter(torch.zeros(1, width), requires_grad=True)
        from models.layers import TimestepEmbedder
        self.time_emb = TimestepEmbedder(width) #nn.Sequential(nn.Linear(1, width), nn.SiLU(inplace=True))
        self.label_emb = nn.Parameter(torch.zeros(num_class + 1, width), requires_grad=True)
        # nn.init.zeros_(self.time_emb.weight)
        # nn.init.zeros_(self.time_emb.bias)

        # patch embedding layer
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, 2*width, self.patch_size, self.patch_size),
            Rearrange("b c h w -> b (h w) c", h=self.grid_size, w=self.grid_size),
            nn.SiLU(inplace=True),
            nn.Linear(2*width, width)
        )
        #!!! is unknown
        self.latent_embed = nn.Sequential(nn.Linear(self.token_channels, 2 * width), nn.LayerNorm(2*width, elementwise_affine=False), nn.SiLU(inplace=True), nn.Linear(2 * width, width)) # nn.Linear(self.token_channels, width) #

        # learnable embeddings
        # scale = width**-0.5
        # self.positional_embedding = nn.Parameter(scale * torch.randn(1, self.seq_len, width))

        # transformer layers
        self.ln_pre = nn.LayerNorm(width, elementwise_affine=False)
        self.transformer = nn.ModuleList([Block(dim=width, num_heads=num_heads, norm_layer=partial(nn.LayerNorm, elementwise_affine=False)) for _ in range(num_layers - 3 * head_layers)])
        self.align_heads = nn.ModuleList([nn.Linear(width, align_width) if align_width != width else nn.Identity() for _ in range(align_layers)])
        self.ln_post = nn.LayerNorm(width, elementwise_affine=False)
        # output layers
        self.encoder_transformer = nn.ModuleList([Block(dim=width, num_heads=num_heads, norm_layer=partial(nn.LayerNorm, elementwise_affine=False)) for _ in range(head_layers)])
        
        self.latent_head = nn.Sequential(nn.Linear(width, self.token_channels), nn.RMSNorm(self.token_channels, elementwise_affine=False))
        self.latent_head_rebuild = nn.Linear(width, self.token_channels)
        nn.init.zeros_(self.latent_head_rebuild.weight)
        nn.init.zeros_(self.latent_head_rebuild.bias)

        self.diffusion_transformer = nn.ModuleList([DiTBlock(dim=width, num_heads=num_heads, norm_layer=partial(nn.LayerNorm, elementwise_affine=False)) for _ in range(head_layers)])
        self.diffusion_headaffine = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width + token_channels))
        self.diffusion_head = nn.Sequential(nn.Linear(width, self.token_channels))
        self.diffusion_outnorm = nn.Sequential(Rearrange("b l d -> b (l d)", l=self.extra_tokens, d=self.token_channels), nn.SyncBatchNorm(self.extra_tokens*self.token_channels, momentum=0.1, affine=False), Rearrange("b (l d) -> b l d", l=self.extra_tokens, d=self.token_channels))
        nn.init.zeros_(self.diffusion_head[-1].weight)
        nn.init.zeros_(self.diffusion_head[-1].bias)
        nn.init.zeros_(self.diffusion_headaffine[-1].weight)
        nn.init.zeros_(self.diffusion_headaffine[-1].bias)
        # self.diffusion_head = ModulatedLinear(width, self.token_channels, norm_layer=partial(nn.LayerNorm, elementwise_affine=False))
        self.cls_head = nn.Sequential(Rearrange("b l d -> b (l d)", l=self.extra_tokens, d=self.token_channels), nn.Linear(self.extra_tokens * self.token_channels, num_class, bias=False))
        nn.init.zeros_(self.cls_head[-1].weight)

        self.decoder_transformer = nn.ModuleList([Block(dim=width, num_heads=num_heads, norm_layer=partial(nn.LayerNorm, elementwise_affine=False)) for _ in range(head_layers)])
        
        self.decoder_innorm = nn.RMSNorm(token_channels, elementwise_affine=False)
        self.encoder_innorm = nn.LayerNorm(width, elementwise_affine=False)

        midratio = 2
        self.img_head = nn.Sequential(
            nn.Linear(width, midratio * width),
            nn.SiLU(inplace=True),
            Rearrange("b (h w) c -> b c h w", h=self.grid_size, w=self.grid_size),
            nn.Conv2d(midratio * width, midratio * self.patch_size * self.patch_size * 3, 1, padding=0),
            Rearrange("b (p1 p2 c) h w -> b c (h p1) (w p2)", p1=self.patch_size, p2=self.patch_size), 
            # here small inner dimension makes activation harmful
            nn.Conv2d(midratio * 3, 3, 3, padding=1)
        )
        #nn.init.zeros_(self.img_head[-1].weight)
        #nn.init.zeros_(self.img_head[-1].bias)
        
        # rotary position embedding
        head_dim = self.transformer[0].attn.head_dim
        # (self.grid_size - 1)/2
        rope_tensor = get_rope_tensor(head_dim, self.grid_size, self.grid_size, max_freq=1, min_freq=1e-4, extra_token=extra_tokens+anchor_tokens).unsqueeze(0)
        self.rope_tensor = nn.Buffer(rope_tensor, persistent=False)

    def applynoise(self, img: Tensor, noise_ratio: float=0.):
        if noise_ratio < 1e-5:
            return img
        B = img.shape[0]
        noise_r = noise_ratio * torch.rand((B, 1, 1, 1), dtype=img.dtype, device=img.device)
        x = noise_r * torch.randn_like(img) + (1-noise_r) * img
        return x
    
    def applymask(self, x: Tensor, mask_ratio: float = 0.):
        if mask_ratio < 1e-5:
            return x
        mask_r = mask_ratio * torch.rand((x.shape[0], 1), device=x.device)
        mask = torch.rand((x.shape[0], x.shape[1]), device=x.device) < mask_r
        x = torch.where(mask.unsqueeze(-1), self.mask_emb.unsqueeze(0), x)
        return x
    
    def ApplyMatryoshkaMask(self, x: Tensor, base_len: int=32, offset: int=2):
        B, L = x.shape[0], x.shape[1]
        idx = base_len * torch.randint(1, 1 + offset + L//base_len, (B, 1), device=x.device)
        mask = torch.arange(0, L, device=x.device) < idx
        x = torch.where(mask.unsqueeze(-1), self.mask_emb.unsqueeze(0), x)
        return x
    
    def random_label_flip(self, label: torch.Tensor, ratio: float=0.1):
        mask = torch.rand_like(label, dtype=torch.float) < ratio
        label = label.masked_fill(mask, self.num_class)
        return label
    
    def default_label(self, x: torch.Tensor):
        return torch.zeros((x.shape[0],), device=x.device, dtype=torch.int) + self.num_class

    
    def modelforward(self, x, checkpoint: bool, z_align: Tensor=None):
        rope = self.rope_tensor.expand(x.shape[0], -1, -1)
        align_loss = 0
        x = self.ln_pre(x)
        for layer_idx, block in enumerate(self.transformer):
            if checkpoint:
                x = torch.utils.checkpoint.checkpoint(block, x, rope, use_reentrant=False)
            else:
                x = block(x, rope)
            if z_align is not None:
                if self.align_startlayer<= layer_idx < self.align_layers + self.align_startlayer:
                    align_loss = align_loss + vfloss(self.align_heads[layer_idx - self.align_startlayer](x[:, :-self.extra_tokens-self.anchor_tokens]), z_align)
        x = self.ln_post(x)
        if z_align is not None:
            return x, align_loss
        return x, None
    
    def aux_modelforward(self, x, checkpoint: bool, B: int, z_align: Tensor=None):
        rope = self.rope_tensor.expand(x.shape[0], -1, -1)
        align_loss1, align_loss2 = 0, 0
        x = self.ln_pre(x)
        for layer_idx, block in enumerate(self.transformer):
            if checkpoint:
                x = torch.utils.checkpoint.checkpoint(block, x, rope, use_reentrant=False)
            else:
                x = block(x, rope)
            if z_align is not None:
                if self.align_startlayer<= layer_idx < self.align_layers + self.align_startlayer:
                    align_loss1 = align_loss1 + vfloss(self.align_heads[layer_idx - self.align_startlayer](x[:B, :-self.extra_tokens]), z_align)
                    align_loss2 = align_loss2 + vfloss(self.align_heads[layer_idx - self.align_startlayer](x[B:, :-self.extra_tokens]), z_align)
        x = self.ln_post(x)
        if z_align is not None:
            return x, (align_loss1, align_loss2)
        return x, None

    def head_modelforward(self, x: Tensor, checkpoint: bool, headtype: str="enc", cond: Tensor=None):
        '''
        headtype: enc, dec, or dif
        '''
        rope = self.rope_tensor.expand(x.shape[0], -1, -1)
        module = {"enc": self.encoder_transformer, "dec": self.decoder_transformer, "dif": self.diffusion_transformer}[headtype]
        for layer_idx, block in enumerate(module):
            if cond is None:
                if checkpoint:
                    x = torch.utils.checkpoint.checkpoint(block, x, rope, use_reentrant=False)
                else:
                    x = block(x, rope)
            else:
                if checkpoint:
                    x = torch.utils.checkpoint.checkpoint(block, x, rope, cond, use_reentrant=False)
                else:
                    x = block(x, rope, cond)
        return x

    def encoder_forward(self, x: Tensor, mask_ratio: float = 0., noise_ratio: float=0., checkpoint: bool=False, z_align: Tensor=None, label: Tensor=None, contain_img: float=0.):
        """forward pass through encoder."""
        if label is None:
            label = self.default_label(x)
        if self.training:
            label = self.random_label_flip(label)

        lcond = self.label_emb[label] - self.label_emb[self.num_class]

        x = self.applynoise(x, noise_ratio)
        z = self.patch_embed(x)
        z = self.applymask(z, mask_ratio)
        
        z = z + self.seq_token_emb
        etokens = self.mask_emb + self.extra_token_emb
        atokens = self.encode_emb + self.anchor_token_emb
        atokens = self.anchor_token_emb.unsqueeze(0).repeat(z.shape[0], 1, 1)
        atokens[:, 0] += lcond
        atokens[:, 1] += self.encode_emb
        z = torch.concat((z, etokens.expand(z.shape[0], -1, -1), atokens.expand(z.shape[0], -1, -1)), dim=1)

        # z = self.encoder_innorm(z)
        # z = self.head_modelforward(z, checkpoint, "enc")
        z, align_loss = self.modelforward(z, checkpoint, z_align)

        z1 = z[:, -self.extra_tokens - self.anchor_tokens:- self.anchor_tokens] - self.extra_token_emb
        z2 = z[:, :-self.extra_tokens - self.anchor_tokens] - self.seq_token_emb
        if contain_img:
            z1 = torch.concat((z2, z1), dim=-2)
        return self.latent_head(z1), self.img_head(z2), align_loss

    def decoder_forward(self, z: Tensor, checkpoint=False, z_align: Tensor=None) -> Tensor:
        """forward pass through decoder."""
        B = z.shape[0]
        label = self.default_label(z)
        t = torch.ones((B,), device=z.device, dtype=z.dtype)
        ret, rec_z1, rec_img, align_loss = self.flow_forward(self.decoder_innorm(z), label, t, checkpoint, z_align)
        return rec_img, rec_z1, align_loss
                
    def flow_forward(self, z: Tensor, label: Tensor, t: Tensor, checkpoint=False, z_align: Tensor=None, mask_ratio: float=0., contain_img: float=0.) -> Tensor:
        """forward pass through decoder."""
        if contain_img:
            z0 = z[:, -self.extra_tokens:]
        else:
            z0 = z
        z = self.applymask(self.latent_embed(z), mask_ratio)
        
        #if self.training:
        #    z = self.ApplyMatryoshkaMask(z, 16, offset=10)

        if self.training:
            label = self.random_label_flip(label)
        lcond = self.label_emb[label] - self.label_emb[self.num_class]
        tcond = self.time_emb(t)# .reshape(-1, 1))
        cond = lcond + tcond
        
        if contain_img:
            zseq = z[:, :-self.extra_tokens]
            if self.training:
                mask = torch.rand((z.shape[0], 1, 1), dtype=zseq.dtype, device=zseq.device) < 1 - contain_img
                zseq = torch.where(mask, self.mask_emb, zseq)
            seqtokens = zseq + self.seq_token_emb.expand(z.shape[0], -1, -1)
            z = z[:, -self.extra_tokens:] + self.extra_token_emb
        else:
            seqtokens = self.mask_emb + self.seq_token_emb.expand(z.shape[0], -1, -1)
            z = z + self.extra_token_emb
        atokens = self.anchor_token_emb.unsqueeze(0).repeat(z.shape[0], 1, 1)
        atokens[:, 0] += lcond
        atokens[:, 1] += tcond
        z = torch.concat((seqtokens, z, atokens), dim=1)
        
        z, align_loss = self.modelforward(z, checkpoint, z_align)
        # z = self.head_modelforward(z, checkpoint, "dif", cond)
        z1 = z[:, -self.extra_tokens - self.anchor_tokens:- self.anchor_tokens] - self.extra_token_emb
        z2 = z[:, :-self.extra_tokens - self.anchor_tokens] - self.seq_token_emb

        affine_s, affine_o, affine_s1 = self.diffusion_headaffine(cond).split(self.width, dim=-1)
        ret = self.diffusion_head((1+affine_s.unsqueeze(1)) * z1 + affine_o.unsqueeze(1)) + affine_s1.unsqueeze(1) * z0
        # ret = (2 ** 0.5) * self.diffusion_outnorm(ret)
        if z_align is not None:
            return ret, self.latent_head_rebuild(z1), self.img_head(z2), align_loss
        return ret, self.latent_head_rebuild(z1), self.img_head(z2), None

# ================================
# Main FlowTok Model
# ================================

from transport import Sampler, create_transport

class FlowTok(nn.Module):
    """
    l-FlowTok: latent denoising makes good visual tokenizers.
    """

    _logged = False

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        vit_enc_model_size: str = "small",
        vit_dec_model_size: str = "base",
        token_channels: int = 16,
        mask_ratio: float=0.7,
        noise_ratio: float=0.5,
        extra_tokens: int=8,
        m_align: float=0.,
        align_width: int=768,
        align_layers: int=6,
        args = None
    ) -> None:
        super().__init__()
        self.mask_ratio = mask_ratio
        self.noise_ratio = noise_ratio
        self.extra_tokens = extra_tokens
        # initialize encoder and decoder
        self.unitok = UniTok(
            img_size=img_size,
            patch_size=patch_size,
            model_size=vit_enc_model_size,
            token_channels=token_channels,
            extra_tokens=extra_tokens,
            m_align=m_align,
            align_width=align_width,
            align_layers=align_layers,
            align_startlayer=args.align_startlayer,
            head_layers=args.head_layer
        )

        # model configuration
        self.seq_h = img_size // patch_size
        self.width = SIZE_DICT[vit_enc_model_size]["width"]

        # setup to-posteriors function
        self.to_posteriors = partial(DiagonalGaussianDistribution, channel_dim=-1)

        params_M = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        logger.info(f"[FlowTok] params: {params_M:.2f}M")

        self.transport = create_transport("Linear", "velocity", use_cosine_loss=True, use_lognorm=False)
        self.sampler = Sampler(self.transport)
        self.sample_fn = self.sampler.sample_ode(
            sampling_method="euler",
            num_steps=int(250),
            timestep_shift=0.3,
        )
        self.align_width = align_width
        self.z_alignnorm = nn.Identity()# nn.SyncBatchNorm(align_width, momentum=0.01, affine=False)
        self.z_alignhead = nn.Identity()# nn.Linear(align_width, align_width)
        
    def freeze_everything_but_decoder(self) -> None:
        """freeze all parameters except the decoder, used for decoder fine-tuning"""
        for param in self.parameters():
            param.requires_grad_(False)

        module_recover = [
            self.unitok.img_head, 
            self.unitok.decoder_transformer, 
            self.unitok.diffusion_head, 
            self.unitok.diffusion_transformer,
            self.unitok.latent_embed,
            self.unitok.decode_emb,
            self.unitok.time_emb,
            self.unitok.label_emb]

        for m in module_recover:
            if hasattr(m, "requires_grad_"):
                m.requires_grad_(True)
            else:
                for param in m.parameters():
                    param.requires_grad_(True)

        params_M = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        logger.info(f"[FlowTok] trainable params: {params_M:.2f}M (after freezing all but decoder)")


    @torch.inference_mode()
    def generate(self, labels):
        """generate samples using the model."""
        device = labels.device
        n_samples = labels.shape[0]
        z = torch.randn(n_samples, self.unitok.extra_tokens, self.unitok.token_channels)
        z = z.to(device)

        model_kwargs = dict(y=labels)
        model_fn = self.velocity

        # generate samples
        samples = self.sample_fn(z, model_fn, **model_kwargs)[-1]
        img = self.unitok.decoder_forward(samples)[0]
        return torch.clamp(img * 0.5 + 0.5, 0.0, 1.0)

    def maskpathaug(self, x):
        B, L = x.shape[0], x.shape[1]
        # ratio = torch.sigmoid(4 + 1 * torch.randn((B, 1, 1), device=x.device, dtype=x.dtype))#.clamp_min_(0.3)
        # ratio = 1-ratio
        ratio = 0.7 * torch.rand((B, 1, 1), device=x.device, dtype=x.dtype)
        mask = torch.rand_like(x) < ratio
        x = torch.where(mask, torch.randn_like(x), x)
        return x

    def pathaug(self, x):
        # x = self.maskpathaug(x)
        B, L = x.shape[0], x.shape[1]
        ratio = torch.sigmoid(3 + 1 * torch.randn((B, L, 1), device=x.device, dtype=x.dtype))
        # ratio = torch.rand((B, L, 1), device=x.device, dtype=x.dtype)
        noise = torch.randn_like(x)
        x = ratio * x + (1-ratio) * noise
        return x

    # @torch.compile
    def forward(self, x: Tensor, label: Tensor, z_align: Tensor, checkpoint: bool=False, contain_img: float=0., enc_only: bool=False):
        if enc_only:
            z = self.unitok.encoder_forward(x, mask_ratio=0., noise_ratio=0., checkpoint=False, z_align=None, label=None, contain_img=False)[0]
            return z

        checkpoint = True
        # checkpoint = False
        B = x.shape[0]
        if z_align is None:
            z_align1 = None
        else:
            z_align1 = self.z_alignnorm(self.z_alignhead(z_align[:, 5:]).flatten(0, -2)).unflatten(0, (B, -1))
        
        z, rec_img1, align_loss1 = self.unitok.encoder_forward(x, mask_ratio=self.mask_ratio, noise_ratio=self.noise_ratio, checkpoint=checkpoint, z_align=z_align1, label=None, contain_img=contain_img)

        z, z_align2 = z, z
        
        t, pathnoise, _ = self.transport.sample(z)
        t = t.to(z)
        alpha_t = t 
        beta_t = 1 - t
        pathz = alpha_t.reshape(-1, 1, 1) * z + beta_t.reshape(-1, 1, 1) * pathnoise
        velopred, rec_z3, y, align_loss3 = self.unitok.flow_forward(pathz, label, t, checkpoint, z_align1, mask_ratio=0., contain_img=contain_img)

        if contain_img:
            z = z[:, -self.extra_tokens:]
            pathnoise = pathnoise[:, -self.extra_tokens:]
            pathz = pathz[:, -self.extra_tokens:]
            z_align2 = z

        cls_pred = self.unitok.cls_head(pathz)
        return z, pathz, pathnoise, y, velopred, (align_loss1, align_loss3), z_align2, (rec_img1, rec_z3, cls_pred)
    
    
    @torch.compile
    def forward_aux(self, x: Tensor, label: Tensor, z_align: Tensor, checkpoint: bool=False, no_perturb: bool=False, separate: bool=False):
        """forward pass through the entire model."""
        '''
        assert x.shape == x_aug.shape
        '''
        B = x.shape[0]
        if z_align is not None:
            z_align = self.z_alignnorm(self.z_alignhead(z_align).flatten(0, -2)).unflatten(0, (B, -1))
        
        if no_perturb:
            return self.forward_noperturb(x, label, z_align, checkpoint)

        if separate:
            return self.forward_separate(x, label, z_align, checkpoint)

        (z, z_nonoise), (align_loss1, align_loss1_1) = self.unitok.encoder_auxforward(x, x, mask_ratio=self.mask_ratio, noise_ratio=self.noise_ratio, checkpoint=checkpoint, z_align=z_align)
        y, align_loss2 = self.unitok.decoder_forward(self.pathaug(z), checkpoint=checkpoint, z_align=z_align)
        
        t, pathnoise, _ = self.transport.sample(z_nonoise)
        t = t.to(z_nonoise)
        alpha_t = t 
        beta_t = 1 - t
        pathz = alpha_t.reshape(-1, 1, 1) * z_nonoise + beta_t.reshape(-1, 1, 1) * pathnoise
        velopred, align_loss3 = self.unitok.flow_forward(pathz, label, t, checkpoint, z_align)
        
        return (z, z_nonoise), pathz, pathnoise, y, velopred, (align_loss1, align_loss2, align_loss3)
    
    def velocity(self, x, t, y):
        velo = self.unitok.flow_forward(x, y, t)[0]
        return velo
    
    def tokenize(self, x: Tensor, no_reshape: bool=False) -> Tensor:
        """tokenize input image and normalize the latent tokens."""
        z = self.unitok.encoder_forward(x, 0., 0.)[0]
        return z
    
    def detokenize(self, z: Tensor) -> Tensor:
        """detokenize latent representation back to image."""
        decoded_images = self.unitok.decoder_forward(z)[0]
        return torch.clamp(decoded_images * 0.5 + 0.5, 0.0, 1.0)

    @torch.inference_mode()
    def reconstruct(self, x: Tensor) -> Tensor:
        """reconstruct input image."""
        return self.detokenize(self.tokenize(x))


# ================================
# Model Factory Functions
# ================================


def FlowTok_SS(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="small", vit_dec_model_size="small", align_width=384, **kwargs)

def FlowTok_SpSp(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="smallplus", vit_dec_model_size="smallplus", align_width=384, **kwargs)

def FlowTok_MM(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="middle", vit_dec_model_size="middle", align_width=384, **kwargs)

def FlowTok_SB(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="small", vit_dec_model_size="base", **kwargs)


def FlowTok_SL(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="small", vit_dec_model_size="large", **kwargs)


def FlowTok_BS(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="base", vit_dec_model_size="small", align_width=384, **kwargs)


def FlowTok_BB(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="base", vit_dec_model_size="base", align_width=384, **kwargs)


def FlowTok_BL(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="base", vit_dec_model_size="large", **kwargs)


def FlowTok_LS(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="large", vit_dec_model_size="small", **kwargs)


def FlowTok_LB(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="large", vit_dec_model_size="base", **kwargs)


def FlowTok_LL(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="large", vit_dec_model_size="large", **kwargs)


def FlowTok_XLXL(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="xl", vit_dec_model_size="xl", **kwargs)


# ================================
# Model Registry
# ================================

FlowTok_models = {
    "FlowTok_SpSp": FlowTok_SpSp,
    "FlowTok_SS": FlowTok_SS,
    "FlowTok_SB": FlowTok_SB,
    "FlowTok_SL": FlowTok_SL,
    "FlowTok_MM": FlowTok_MM,
    "FlowTok_BS": FlowTok_BS,
    "FlowTok_BB": FlowTok_BB,
    "FlowTok_BL": FlowTok_BL,
    "FlowTok_LS": FlowTok_LS,
    "FlowTok_LB": FlowTok_LB,
    "FlowTok_LL": FlowTok_LL,
    "FlowTok_XLXL": FlowTok_XLXL,
}
