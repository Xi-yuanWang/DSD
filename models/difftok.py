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
        coords_all = torch.concat((coords_all, (torch.zeros_like(coords_all[:1]) + 0.5).repeat(extra_token, 1)), dim=0)
    angle = coords_all @ freqs_2d
    rope_tensor = torch.cat([angle.cos(), angle.sin()], dim=-1)
    return rope_tensor


# ================================
# Neural Network Components
# ================================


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
        norm_layer=partial(nn.RMSNorm, eps=1e-6),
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


# ================================
# Encoder and Decoder
# ================================


class Encoder(nn.Module):
    """vision Transformer encoder with masked autoencoding capability."""

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        model_size: str = "base",
        token_channels: int = 16,
        extra_tokens: int = 8,
        use_tail_norm: bool=False
    ) -> None:
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = self.img_size // self.patch_size
        self.seq_len = self.grid_size**2
        self.model_size = model_size
        self.tail_norm = nn.LayerNorm(token_channels, elementwise_affine=False, bias=False)
        self.token_channels = token_channels * 2

        size_dict = SIZE_DICT[self.model_size]
        num_layers, num_heads, width = size_dict["layers"], size_dict["heads"], size_dict["width"]
        self.width = width

        self.extra_tokens = extra_tokens
        self.extra_token_emb = nn.Parameter(torch.randn(extra_tokens, width), requires_grad=True)

        # patch embedding layer
        self.patch_embed = nn.Sequential(
            nn.Conv2d(3, width, self.patch_size, self.patch_size, bias=False),
            Rearrange("b c h w -> b (h w) c", h=self.grid_size, w=self.grid_size),
            nn.LayerNorm(width, elementwise_affine=False, bias=False)
        )

        # learnable embeddings
        scale = width**-0.5
        self.positional_embedding = nn.Parameter(scale * torch.randn(1, self.seq_len, width))

        # transformer layers
        norm_layer = partial(nn.RMSNorm, eps=1e-6)
        self.ln_pre = norm_layer(width)
        self.transformer = nn.ModuleList(
            [Block(dim=width, num_heads=num_heads, norm_layer=norm_layer) for _ in range(num_layers)]
        )
        self.ln_post = norm_layer(width)
        self.latent_head = nn.Linear(width, self.token_channels)

        self.diffusion_head = nn.Linear(width, self.token_channels//2)

        # rotary position embedding
        head_dim = self.transformer[0].attn.head_dim
        rope_tensor = get_rope_tensor(head_dim, self.grid_size, self.grid_size, extra_token=extra_tokens).unsqueeze(0)
        self.rope_tensor = nn.Buffer(rope_tensor, persistent=False)
        params_M = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        logger.info(f"[FlowTok-Encoder] params: {params_M:.2f}M, {model_size}-{num_layers}-{width}")

    def unpatchify(self, x: Tensor, chans: int, patch_size: int) -> Tensor:
        """convert patches back to image format."""
        bsz = x.shape[0]
        h_ = w_ = self.grid_size
        x = x.reshape(bsz, h_, w_, chans, patch_size, patch_size)
        x = torch.einsum("nhwcpq->nchpwq", x)
        x = x.reshape(bsz, chans, h_ * patch_size, w_ * patch_size)
        return x

    def mask_and_noise(self, x: Tensor, mask_ratio: float = 0., noise_ratio: float=0., return_ratio: bool=False):
        B = x.shape[0]
        noise_r = noise_ratio * torch.rand((B, 1, 1), dtype=x.dtype, device=x.device)
        x = noise_r * torch.randn_like(x) + (1-noise_r) * x
        mask_r = mask_ratio * torch.rand((x.shape[0], 1), device=x.device)
        mask = torch.rand((x.shape[0], self.seq_len), device=x.device) < mask_r
        x = x.masked_fill_(mask.unsqueeze(-1), 0.)
        if return_ratio:
            return x, noise_r.flatten(), mask_r.flatten()
        return x

    def modelforward(self, x, rope, checkpoint: bool):
        x = torch.concat((x, self.extra_token_emb.unsqueeze(0).repeat(x.shape[0], 1, 1)), dim=1)
        x = self.ln_pre(x)
        for block in self.transformer:
            if checkpoint:
                x = torch.utils.checkpoint.checkpoint(block, x, rope)
            else:
                x = block(x, rope)
        x = x[:, :-self.extra_tokens]
        x = self.ln_post(x)
        return x

    def token_head(self, x):
        tokens: Tensor = self.latent_head(x)
        mean, logvar = tokens.chunk(2, -1)
        tokens = torch.concat((self.tail_norm(mean), logvar), dim=-1)
        return tokens

    def velo_head(self, x):
        velo: Tensor = self.diffusion_head(x)
        return velo

    def forward(self, x: Tensor, mask_ratio: float = 0., noise_ratio: float=0., checkpoint: bool=False, return_velo: bool=False):
        """forward pass through encoder."""
        x = self.mask_and_noise(self.patch_embed(x), mask_ratio, noise_ratio) + self.positional_embedding
        rope = self.rope_tensor.expand(x.shape[0], -1, -1)
        x = self.modelforward(x, rope, checkpoint)
        if return_velo:
            return self.token_head(x), self.velo_head(x)
        return self.token_head(x)

    def auxforward(self, x: Tensor, x1: Tensor, mask_ratio: float = 0., noise_ratio: float=0., checkpoint: bool=False):
        """forward pass through encoder."""
        B = x.shape[0]
        x, noise_r, mask_r = self.mask_and_noise(self.patch_embed(x), mask_ratio, noise_ratio, return_ratio=True)
        x = x + self.positional_embedding
        x1 = self.mask_and_noise(self.patch_embed(x1), 0., 0.) + self.positional_embedding
        x = torch.concat((x, x1), dim=0)
        rope = self.rope_tensor.expand(x.shape[0], -1, -1)
        return self.token_head(self.modelforward(x, rope, checkpoint)), noise_r, mask_r


class Decoder(nn.Module):
    """vision Transformer decoder with mask tokens for image reconstruction."""

    def __init__(
        self,
        img_size: int = 256,
        patch_size: int = 16,
        model_size: str = "base",
        token_channels: int = 16,
        extra_tokens: int = 8,
        num_class: int = 1000
    ) -> None:
        super().__init__()
        self.num_class = num_class
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = self.img_size // self.patch_size
        self.model_size = model_size
        self.token_channels = token_channels
        self.seq_len = self.grid_size**2

        params = SIZE_DICT[self.model_size]
        num_layers, num_heads, width = params["layers"], params["heads"], params["width"]

        # learnable embeddings
        scale = width**-0.5
        self.positional_embedding = nn.Parameter(scale * torch.randn(1, self.seq_len, width))
        self.mask_token = nn.Parameter(scale * torch.randn(1, 1, width))
        self.label_emb = nn.Embedding(num_class + 1, width)

        self.headnorm = nn.LayerNorm(self.token_channels, elementwise_affine=False, bias=False)

        self.extra_tokens = extra_tokens
        self.extra_token_emb = nn.Parameter(torch.randn((extra_tokens, width)), requires_grad=True)

        # decoder layers
        self.decoder_embed = nn.Linear(self.token_channels, width)
        norm_layer = partial(nn.RMSNorm, eps=1e-6)
        self.ln_pre = norm_layer(width)
        self.transformer = nn.ModuleList(
            [Block(dim=width, num_heads=num_heads, norm_layer=norm_layer) for _ in range(num_layers)]
        )
        self.ln_post = norm_layer(width)

        # output layers
        self.ffn = nn.Sequential(
            Rearrange("b (h w) c -> b c h w", h=self.grid_size, w=self.grid_size),
            nn.Conv2d(width, self.patch_size * self.patch_size * 3, 1, padding=0),
            Rearrange("b (p1 p2 c) h w -> b c (h p1) (w p2)", p1=self.patch_size, p2=self.patch_size),
        )
        self.conv_out = nn.Conv2d(3, 3, 3, padding=1)

        self.time_emb = nn.Sequential(nn.Linear(1, width), nn.SiLU(inplace=True), nn.Linear(width, width))

        # rotary position embedding
        head_dim = self.transformer[0].attn.head_dim
        rope_tensor = get_rope_tensor(head_dim, self.grid_size, self.grid_size, extra_token=extra_tokens).unsqueeze(0)
        self.rope_tensor = nn.Buffer(rope_tensor, persistent=False)

        params_M = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        logger.info(f"[FlowTok-Decoder] params: {params_M:.2f}M, {model_size}-{num_layers}-{width}")

    def random_label_flip(self, label: torch.Tensor, ratio: float=0.1):
        mask = torch.rand_like(label, dtype=torch.float) < ratio
        label = label.masked_fill_(mask, self.num_class)
        return label


    def forward(self, z_latents: Tensor, label: Tensor=None, t: Tensor=None, checkpoint=False) -> Tensor:
        """forward pass through decoder."""
        z = self.decoder_embed(self.headnorm(z_latents))
        bsz, seq_len, _ = z.shape

        z = z + self.positional_embedding

        if label is None:
            label = torch.zeros((bsz,), dtype=torch.int, device=z_latents.device) + self.num_class
        if t is None:
            t = torch.ones((bsz, 1), dtype=torch.float, device=z_latents.device)
        if self.training:
            label = self.random_label_flip(label)
        etokens = self.label_emb(label) + self.time_emb(t.reshape(-1, 1))
        etokens = self.extra_token_emb + etokens.unsqueeze(-2)
        z = torch.concat((z, etokens), dim=1)
        z = self.ln_pre(z)
        rope = self.rope_tensor.expand(bsz, -1, -1)
        for block in self.transformer:
            if checkpoint:
                z = torch.utils.checkpoint.checkpoint(block.forward, z, rope)
            else:
                z = block(z, rope)
        z = z[:, :-self.extra_tokens]
        z = self.ln_post(z)
        z = self.ffn(z)
        z = self.conv_out(z)
        return z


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
        use_znorm: bool=False
    ) -> None:
        super().__init__()
        self.mask_ratio = mask_ratio
        self.noise_ratio = noise_ratio
        # initialize encoder and decoder
        self.encoder = Encoder(
            img_size=img_size,
            patch_size=patch_size,
            model_size=vit_enc_model_size,
            token_channels=token_channels,
            extra_tokens=extra_tokens,
            use_tail_norm=use_znorm
        )
        self.decoder = Decoder(
            img_size=img_size,
            patch_size=patch_size,
            model_size=vit_dec_model_size,
            token_channels=token_channels,
            extra_tokens=extra_tokens,
        )

        # model configuration
        self.seq_h = img_size // patch_size
        self.width = SIZE_DICT[vit_enc_model_size]["width"]

        # initialize weights
        self.apply(self._init_weights)

        # setup to-posteriors function
        self.to_posteriors = partial(DiagonalGaussianDistribution, channel_dim=-1)

        params_M = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        logger.info(f"[FlowTok] params: {params_M:.2f}M")

        self.transport = create_transport(use_cosine_loss=True, use_lognorm=True)
        self.sampler = Sampler(self.transport)
        self.sample_fn = self.sampler.sample_ode(
            sampling_method="euler",
            num_steps=int(250),
            timestep_shift=0.3,
        )

    def _init_weights(self, module: nn.Module) -> None:
        """initialize the weights."""
        if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d)):
            module.weight.data = nn.init.trunc_normal_(module.weight.data, mean=0.0, std=0.02)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Embedding):
            module.weight.data = nn.init.trunc_normal_(module.weight.data, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            if module.elementwise_affine:
                module.bias.data.zero_()
                module.weight.data.fill_(1.0)

    def freeze_everything_but_decoder(self, no_freeze_enc_head: bool=False) -> None:
        """freeze all parameters except the decoder, used for decoder fine-tuning"""
        for param in self.parameters():
            param.requires_grad = False

        for param in self.decoder.parameters():
            param.requires_grad = True
        
        if no_freeze_enc_head:
            print("keep latent head!!!")
            for param in self.encoder.latent_head.parameters():
                param.requires_grad = True

        params_M = sum(p.numel() for p in self.parameters() if p.requires_grad) / 1e6
        logger.info(f"[FlowTok] trainable params: {params_M:.2f}M (after freezing all but decoder)")


    @torch.inference_mode()
    def generate(self, labels):
        """generate samples using the model."""
        device = labels.device
        n_samples = labels.shape[0]
        z = torch.randn(n_samples, 256, self.encoder.token_channels//2)
        z = z.to(device)

        model_kwargs = dict(y=labels)
        model_fn = self.velocity

        # generate samples
        samples = self.sample_fn(z, model_fn, **model_kwargs)[-1]
        img = self.decoder.forward(samples, label=labels, t=None)
        return img

    def pathaug(self, x):
        B = x.shape[0]
        ratio = torch.rand((B, 1, 1), device=x.device, dtype=x.dtype)
        noise = torch.randn_like(x)
        x = ratio * x + (1-ratio) * noise
        return x

    @torch.compile
    def forward(self, x: Tensor, label: Tensor, alpha_t: Tensor, beta_t: Tensor, checkpoint=False):
        """forward pass through the entire model."""
        '''
        assert x.shape == x_aug.shape
        '''
        B = x.shape[0]

        z, noise_r, mask_r = self.encoder.auxforward(x, x, mask_ratio=self.mask_ratio, noise_ratio=self.noise_ratio, checkpoint=checkpoint)
        z = self.to_posteriors(z).mean
        z, z_nonoise = z[:B], z[B:]
        z = self.pathaug(z)

        pathnoise = torch.randn_like(z_nonoise)
        pathz = alpha_t.reshape(-1, 1, 1) * z_nonoise + beta_t.reshape(-1, 1, 1) * pathnoise

        y = self.decoder.forward(
            torch.concat((z, pathz), dim=0), 
            label=torch.concat((label, label), dim=0), 
            t=torch.concat((torch.ones_like(alpha_t), alpha_t), dim=0), 
            checkpoint=checkpoint)
        
        y, haty = y[:B], y[B:]
        re_z, velopred = self.encoder.forward(haty, mask_ratio=0., noise_ratio=0., checkpoint=checkpoint, return_velo=True)
        re_z = self.to_posteriors(re_z).mean
        return z, z_nonoise, pathz, pathnoise, y, haty, re_z, velopred, noise_r, mask_r
    
    @torch.compile
    def sample_one_step(self, z: Tensor, label: Tensor, alpha_t):
        """forward pass through the entire model."""
        y = self.decoder.forward(
            z, 
            label=label, 
            t=alpha_t)
        velo = self.encoder.forward(y, mask_ratio=0., noise_ratio=0, return_velo=True)[1]
        return y, velo
    
    def velocity(self, x, t, y):
        velo = self.sample_one_step(x, y, t)[1]
        return velo
    
    def tokenize(self, x: Tensor, no_reshape: bool=False) -> Tensor:
        """tokenize input image and normalize the latent tokens."""
        z = self.encoder.forward(x, 0., 0.)
        posteriors = self.to_posteriors(z)
        z = posteriors.mean
        if no_reshape:
            return z
        return rearrange(z, "b (h w) c -> b c h w", h=self.seq_h)

    def detokenize(self, z: Tensor, labels: Tensor=None) -> Tensor:
        """detokenize latent representation back to image."""
        z = rearrange(z, "b c h w -> b (h w) c")
        decoded_images = self.decoder.forward(z, labels)
        return torch.clamp(decoded_images * 0.5 + 0.5, 0.0, 1.0)

    @torch.inference_mode()
    def reconstruct(self, x: Tensor, labels: Tensor) -> Tensor:
        """reconstruct input image."""
        return self.detokenize(self.tokenize(x), labels)


# ================================
# Model Factory Functions
# ================================


def FlowTok_SS(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="small", vit_dec_model_size="small", **kwargs)

def FlowTok_MM(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="middle", vit_dec_model_size="middle", **kwargs)

def FlowTok_SB(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="small", vit_dec_model_size="base", **kwargs)


def FlowTok_SL(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="small", vit_dec_model_size="large", **kwargs)


def FlowTok_BS(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="base", vit_dec_model_size="small", **kwargs)


def FlowTok_BB(**kwargs) -> FlowTok:
    return FlowTok(vit_enc_model_size="base", vit_dec_model_size="base", **kwargs)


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
