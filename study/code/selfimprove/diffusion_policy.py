"""Diffusion policy on images or low-dimensional observations, with room for SOE's exploration path.

    condition     cond = image features (one ResNet-18 per camera) + low-dim observations
    normal path   actions ~ denoise(cond)
    SOE           actions ~ denoise(q(z)), z made from p(cond) and noise                  (explore.py)
    SIME          actions ~ denoise(cond + noise), fresh noise at every denoising step    (explore.py)

Adapted from Diffusion Policy (Chi et al., https://github.com/real-stanford/diffusion_policy, MIT, see
THIRD_PARTY.md); only the parts used here are kept. Below diffusion_policy/ there:
    model/vision/multi_image_obs_encoder.py   ObsEncoder
    model/vision/crop_randomizer.py           ObsEncoder.crop (there taken from robomimic)
    common/normalize_util.py                  _range_normalizer
    model/diffusion/conditional_unet1d.py, conv1d_components.py, positional_embedding.py
                                              ConditionalUnet1D and its blocks (there adapted from
                                              Planning with Diffusion)
    policy/diffusion_unet_image_policy.py     DiffusionPolicy: the loss and the sampling loop
    config/train_diffusion_unet_image_workspace.yaml, train_diffusion_unet_real_image_workspace.yaml
                                              the settings of the DDPM and of the DDIM schedule
Modules are built, and random numbers drawn, in a fixed order: the same seed always gives the same
initial weights, losses and actions.
"""

import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from diffusers.schedulers.scheduling_ddim import DDIMScheduler
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from selfimprove.explore import ExplorationPath, sime_condition

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# -- observation encoder --------------------------------------------------------------------------


def _group_norm(module):
    """Replace every BatchNorm2d by a GroupNorm with 16 channels per group."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, nn.GroupNorm(child.num_features // 16, child.num_features))
        else:
            _group_norm(child)
    return module


class ObsEncoder(nn.Module):
    """Images through one ResNet-18 each (not pretrained, GroupNorm, ``image_features`` outputs),
    then the low-dim observations, unnormalized; keys in alphabetical order within each kind.

    Images come in as floats in [0, 1], shape (B, 3, H, W). With a ``crop_shape``, in training every
    image is randomly cropped to it, at evaluation centre-cropped; without one (SOE's setting) images
    are used whole. Then normalized with ImageNet's statistics.

    ``low_dim_bounds`` ({key: (min, max)}) normalizes as Diffusion Policy's training does before its
    encoder: images go from [0, 1] to [-1, 1] before ImageNet's normalization, and the low-dim keys
    given go to [-1, 1] by their range over the training data (Diffusion Policy gives positions and
    gripper joints; quaternions stay as they are). Its low-dim policies instead divide the whole
    observation by one number, its largest absolute value over the data (``normalizer_from_stat``);
    bounds of (-M, M) for every key give the same, up to float rounding (actions.global_low_dim_bounds).
    """

    def __init__(self, obs_meta, crop_shape=None, image_features=64, low_dim_bounds=None):
        super().__init__()
        self.symmetric_images = low_dim_bounds is not None
        self.low_dim_scale, self.low_dim_offset = {}, {}
        for k, (lo, hi) in (low_dim_bounds or {}).items():
            self.low_dim_scale[k], self.low_dim_offset[k] = _range_normalizer(lo, hi)
        self.rgb_keys = sorted(k for k, m in obs_meta.items() if m["type"] == "rgb")
        self.low_dim_keys = sorted(k for k, m in obs_meta.items() if m["type"] == "low_dim")
        self.shapes = {k: tuple(m["shape"]) for k, m in obs_meta.items()}
        self.crop_shape = None if crop_shape is None else tuple(crop_shape)
        self.nets = nn.ModuleDict()
        if self.rgb_keys:  # low-dim policies have no camera and build no ResNet
            resnet = torchvision.models.resnet18(weights=None)  # one net, copied per camera
            # SOE's setting projects the 512 pooled features to ``image_features`` numbers; None keeps
            # all 512, as Diffusion Policy does
            resnet.fc = nn.Identity() if image_features is None else nn.Linear(resnet.fc.in_features, image_features)
            self.nets = nn.ModuleDict({k: _group_norm(copy.deepcopy(resnet)) for k in self.rgb_keys})
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        with torch.no_grad():  # one forward pass to learn the size; with crops it also draws their offsets
            self.output_dim = self({k: torch.zeros((1, *s)) for k, s in self.shapes.items()}).shape[1]

    def crop(self, images):
        if self.crop_shape is None:
            return images
        h, w = images.shape[-2:]
        ch, cw = self.crop_shape
        if not self.training:
            top, left = int(round((h - ch) / 2.0)), int(round((w - cw) / 2.0))
            return images[..., top : top + ch, left : left + cw]
        b = images.shape[0]
        # the offsets are drawn on the CPU, in [0, h - ch) and [0, w - cw)
        top = ((h - ch) * torch.rand(b, 1)).long().to(images.device)
        left = ((w - cw) * torch.rand(b, 1)).long().to(images.device)
        rows = (top + torch.arange(ch, device=images.device))[:, None, :, None]
        cols = (left + torch.arange(cw, device=images.device))[:, None, None, :]
        batch = torch.arange(b, device=images.device)[:, None, None, None]
        chan = torch.arange(images.shape[1], device=images.device)[None, :, None, None]
        return images[batch, chan, rows, cols]

    def forward(self, obs):
        features = []
        for k in self.rgb_keys:
            img = self.crop(obs[k])
            if self.symmetric_images:
                img = img * 2.0 - 1.0
            features.append(self.nets[k]((img - self.mean) / self.std))
        for k in self.low_dim_keys:
            x = obs[k]
            if k in self.low_dim_scale:
                x = x * self.low_dim_scale[k].to(x) + self.low_dim_offset[k].to(x)
            features.append(x)
        return torch.cat(features, dim=-1)


def _range_normalizer(lo, hi, eps=1e-7):
    """Diffusion Policy's get_range_normalizer_from_stat: (scale, offset) taking [lo, hi] to
    [-1, 1] per dimension; a dimension without range is only shifted (to 0 at lo)."""
    lo, hi = torch.as_tensor(lo, dtype=torch.float32), torch.as_tensor(hi, dtype=torch.float32)
    span = hi - lo
    flat = span < eps
    span = torch.where(flat, torch.full_like(span, 2.0), span)
    scale = 2.0 / span
    offset = torch.where(flat, -lo, -1.0 - scale * lo)
    return scale, offset


# -- denoiser -----------------------------------------------------------------------------------


class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        half = self.dim // 2
        freq = torch.exp(torch.arange(half, device=x.device) * -(math.log(10000) / (half - 1)))
        emb = x[:, None] * freq[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class Unsqueeze(nn.Module):
    def forward(self, x):
        return x.unsqueeze(-1)


class Downsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv1d(dim, dim, 3, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Upsample1d(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.ConvTranspose1d(dim, dim, 4, 2, 1)

    def forward(self, x):
        return self.conv(x)


class Conv1dBlock(nn.Module):
    """Conv1d, GroupNorm, Mish."""

    def __init__(self, in_channels, out_channels, kernel_size, n_groups=8):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size, padding=kernel_size // 2),
            nn.GroupNorm(n_groups, out_channels),
            nn.Mish(),
        )

    def forward(self, x):
        return self.block(x)


class ConditionalResidualBlock1D(nn.Module):
    """Two conv blocks with FiLM conditioning (per-channel scale and bias) in between."""

    def __init__(self, in_channels, out_channels, cond_dim, kernel_size, n_groups):
        super().__init__()
        self.out_channels = out_channels
        self.blocks = nn.ModuleList(
            [
                Conv1dBlock(in_channels, out_channels, kernel_size, n_groups),
                Conv1dBlock(out_channels, out_channels, kernel_size, n_groups),
            ]
        )
        self.cond_encoder = nn.Sequential(nn.Mish(), nn.Linear(cond_dim, out_channels * 2), Unsqueeze())
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def forward(self, x, cond):
        out = self.blocks[0](x)
        film = self.cond_encoder(cond).reshape(x.shape[0], 2, self.out_channels, 1)
        out = film[:, 0] * out + film[:, 1]
        out = self.blocks[1](out)
        return out + self.residual_conv(x)


class ConditionalUnet1D(nn.Module):
    """Predicts the noise in an action chunk, conditioned on the diffusion step and an observation feature.

    Parameters have Diffusion Policy's names, and modules are built in its order (step encoder, middle,
    down, up, final).
    """

    def __init__(self, action_dim, cond_dim, step_embed_dim, down_dims, kernel_size, n_groups):
        super().__init__()
        dims = [action_dim, *down_dims]
        in_out = list(zip(dims[:-1], dims[1:]))
        cond_dim = step_embed_dim + cond_dim

        def block(c_in, c_out):
            return ConditionalResidualBlock1D(c_in, c_out, cond_dim, kernel_size, n_groups)

        step_encoder = nn.Sequential(
            SinusoidalPosEmb(step_embed_dim),
            nn.Linear(step_embed_dim, step_embed_dim * 4),
            nn.Mish(),
            nn.Linear(step_embed_dim * 4, step_embed_dim),
        )
        self.mid_modules = nn.ModuleList([block(dims[-1], dims[-1]), block(dims[-1], dims[-1])])
        down = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        block(c_in, c_out),
                        block(c_out, c_out),
                        Downsample1d(c_out) if i < len(in_out) - 1 else nn.Identity(),
                    ]
                )
                for i, (c_in, c_out) in enumerate(in_out)
            ]
        )
        up = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        block(c_out * 2, c_in),
                        block(c_in, c_in),
                        Upsample1d(c_in) if i < len(in_out) - 1 else nn.Identity(),
                    ]
                )
                for i, (c_in, c_out) in enumerate(reversed(in_out[1:]))
            ]
        )
        final = nn.Sequential(
            Conv1dBlock(down_dims[0], down_dims[0], kernel_size),
            nn.Conv1d(down_dims[0], action_dim, 1),
        )
        self.diffusion_step_encoder, self.up_modules, self.down_modules, self.final_conv = step_encoder, up, down, final

    def forward(self, sample, timestep, cond):
        """sample (B, T, action_dim), timestep (B,) or scalar, cond (B, cond_dim) -> (B, T, action_dim)."""
        x = sample.transpose(1, 2)
        if not torch.is_tensor(timestep):
            timestep = torch.tensor([timestep], dtype=torch.long, device=x.device)
        elif timestep.dim() == 0:
            timestep = timestep[None].to(x.device)
        feature = torch.cat([self.diffusion_step_encoder(timestep.expand(x.shape[0])), cond], dim=-1)

        skips = []
        for res1, res2, down in self.down_modules:
            x = res2(res1(x, feature), feature)
            skips.append(x)
            x = down(x)
        for mid in self.mid_modules:
            x = mid(x, feature)
        for res1, res2, up in self.up_modules:
            x = torch.cat((x, skips.pop()), dim=1)
            x = up(res2(res1(x, feature), feature))
        return self.final_conv(x).transpose(1, 2)


# -- policy ---------------------------------------------------------------------------------------

GOOD, BAD, UNKNOWN = 1, 0, 2  # the advantage indicator, see DiffusionPolicy


class DiffusionPolicy(nn.Module):
    """A plain diffusion policy (``latent_dim`` 0), or one with SOE's exploration path beside it.

    Actions are chunks of ``horizon`` normalized actions (actions.py). With the exploration path,
    training optimizes both at once (``losses`` and ``backward``); the path does not change the policy.

    ``obs_steps`` > 1 conditions on that many consecutive observations, each encoded on its own and
    the features concatenated (observations then come as (B, obs_steps, ...)). ``sampler`` "ddim" is
    deterministic given the initial noise (SOE's setting), "ddpm" draws fresh noise at every denoising
    step (Diffusion Policy's and UF-OPS's). ``low_dim_bounds``: Diffusion Policy's normalization of the
    observations (ObsEncoder). The defaults are SOE's setting.

    ``indicator_dim`` > 0 is advantage conditioning, for learning from the good parts of failures: the
    denoiser is also told whether the chunk was good, bad or unknown (an embedding of ``indicator_dim``
    numbers after the observation features). In training a share ``p_unknown`` of the samples gets
    "unknown"; sampling asks for "good". ``last_cond`` stays the observation features alone, the input
    of a learned scorer.
    """

    def __init__(
        self,
        obs_meta,
        action_dim,
        horizon=20,
        crop_shape=None,
        image_features=64,
        num_inference_steps=20,
        down_dims=(512, 1024, 2048),
        kernel_size=5,
        n_groups=8,
        step_embed_dim=256,
        latent_dim=0,
        latent_hidden_dim=128,
        kl_weight=1e-3,
        obs_steps=1,
        sampler="ddim",
        low_dim_bounds=None,
        indicator_dim=0,
        p_unknown=0.0,
    ):
        super().__init__()
        self.obs_meta = {k: {"shape": list(m["shape"]), "type": m["type"]} for k, m in obs_meta.items()}
        self.action_dim, self.horizon, self.num_inference_steps = action_dim, horizon, num_inference_steps
        self.latent_dim, self.kl_weight, self.obs_steps = latent_dim, kl_weight, obs_steps
        self.encoder = ObsEncoder(obs_meta, crop_shape, image_features, low_dim_bounds)
        cond_dim = self.encoder.output_dim * obs_steps
        self.exploration = ExplorationPath(cond_dim, latent_dim, latent_hidden_dim) if latent_dim > 0 else None
        if indicator_dim > 0 and latent_dim > 0:
            raise ValueError("advantage conditioning is for plain Diffusion Policy (latent_dim 0)")
        self.p_unknown = p_unknown
        self.indicator = nn.Embedding(3, indicator_dim) if indicator_dim > 0 else None
        self.unet = ConditionalUnet1D(
            action_dim, cond_dim + indicator_dim, step_embed_dim, down_dims, kernel_size, n_groups
        )
        if sampler == "ddim":
            self.scheduler = DDIMScheduler(
                num_train_timesteps=100,
                beta_start=0.0001,
                beta_end=0.02,
                beta_schedule="squaredcos_cap_v2",
                clip_sample=True,
                set_alpha_to_one=True,
                steps_offset=0,
                prediction_type="epsilon",
            )
        elif sampler == "ddpm":
            self.scheduler = DDPMScheduler(
                num_train_timesteps=100,
                beta_start=0.0001,
                beta_end=0.02,
                beta_schedule="squaredcos_cap_v2",
                variance_type="fixed_small",
                clip_sample=True,
                prediction_type="epsilon",
            )
        else:
            raise ValueError(f"unknown sampler {sampler!r}")
        self.last_eps = None  # see sample_actions
        self.last_cond = None  # see sample_actions

    def _with_indicator(self, cond, indicator=None):
        """The denoiser's condition: the observation features, with the indicator's embedding when the
        policy has one (``indicator`` None: good for every row)."""
        if self.indicator is None:
            return cond
        if indicator is None:
            indicator = torch.full((cond.shape[0],), GOOD, dtype=torch.long, device=cond.device)
        return torch.cat([cond, self.indicator(indicator)], dim=-1)

    # -- training -------------------------------------------------------------------------------
    def denoising_loss(self, cond, actions):
        """Diffusion loss: predict the noise added to the action chunk at a random step."""
        noise = torch.randn(actions.shape, device=actions.device)
        t = torch.randint(0, self.scheduler.config.num_train_timesteps, (actions.shape[0],), device=actions.device)
        pred = self.unet(self.scheduler.add_noise(actions, noise, t), t, cond)
        return F.mse_loss(pred, noise, reduction="none").reshape(len(actions), -1).mean()

    def encode(self, obs):
        """The condition: the observation encoder's features, of every observation step in turn."""
        if self.obs_steps == 1:
            return self.encoder(obs)
        b = next(iter(obs.values())).shape[0]
        flat = {k: v.reshape(b * self.obs_steps, *v.shape[2:]) for k, v in obs.items()}
        return self.encoder(flat).reshape(b, -1)

    def losses(self, obs, actions, indicator=None):
        """The training losses. ``loss`` is their sum. With the exploration path there are ``plain`` (the
        policy's own diffusion loss), ``explored`` (the same from the decoded latent) and ``kl``. With
        advantage conditioning, ``indicator`` (B,) gives each sample's label (GOOD or BAD)."""
        cond = self.encode(obs)
        if self.indicator is not None:
            if indicator is None:
                raise ValueError("an advantage-conditioned policy trains on labelled samples")
            unknown = torch.rand(indicator.shape, device=indicator.device) < self.p_unknown
            cond = self._with_indicator(cond, torch.where(unknown, torch.full_like(indicator, UNKNOWN), indicator))
        elif indicator is not None:
            raise ValueError("labels given to a policy without advantage conditioning")
        if self.exploration is None:
            plain = self.denoising_loss(cond, actions)
            return {"loss": plain, "plain": plain}
        decoded, kl = self.exploration.training_sample(cond)
        plain = self.denoising_loss(cond, actions)
        explored = self.denoising_loss(decoded, actions)
        return {"loss": plain + explored + self.kl_weight * kl, "plain": plain, "explored": explored, "kl": kl}

    def backward(self, losses):
        """The policy's own loss trains encoder and denoiser; the exploration path's losses train only
        the exploration path."""
        losses["plain"].backward()
        if self.exploration is not None:
            self.exploration.backward(losses["explored"], self.kl_weight * losses["kl"])

    # -- sampling -------------------------------------------------------------------------------
    @torch.no_grad()
    def sample_actions(self, obs, explore=None, scale=None, eps=None):
        """An action chunk (B, horizon, action_dim), normalized.

        ``explore``: None (the normal path), "soe" (the exploration path, noise scale ``scale``) or
        "sime" (noise of scale ``scale`` on the condition at every denoising step). After an "soe"
        call, ``last_eps`` holds the standard normal noise of the latent (B, latent_dim), which together
        with the observation determines the exploration; otherwise it is None. ``last_cond`` holds the
        observation encoder's output (B, cond_dim) of every call (the input of a learned scorer).

        ``eps`` (soe only): use this latent noise instead of drawing it, to reuse a stored exploration.
        The noise is still drawn and discarded, so the diffusion noise that follows is the one the same
        seed gives without ``eps``: a stored eps with its own seed gives back its chunk exactly.
        """
        return self.sample_from_cond(self.encode(obs), explore, scale, eps)

    @torch.no_grad()
    def sample_rows(self, cond, explore, scales, generators):
        """Chunks for a batch whose rows each have their own random generator and exploration, so that
        one call serves many episodes and many plans of each. Row i explores as ``explore[i]``
        (None, "soe" or "sime") with noise scale ``scales[i]``, and draws from ``generators[i]`` what
        ``sample_from_cond`` draws for one row after seeding: SOE's latent noise, the initial noise,
        then at every denoising step SIME's condition noise and the DDPM noise; so a row gets its chunk
        whichever rows are computed with it, up to floating point. Returns the chunks
        (B, horizon, action_dim) and each row's SOE latent noise (None for the others)."""
        rows = cond.shape[0]
        soe = [i for i in range(rows) if explore[i] == "soe"]
        sime = [i for i in range(rows) if explore[i] == "sime"]
        if any(e not in (None, "soe", "sime") for e in explore):
            raise ValueError(f"unknown exploration in {set(explore)}")
        eps = [None] * rows
        if soe:
            drawn = torch.cat(
                [torch.randn((1, self.latent_dim), generator=generators[i], device=cond.device) for i in soe]
            )
            scale = torch.tensor([[scales[i]] for i in soe], dtype=cond.dtype, device=cond.device)
            explored = self.exploration.explore(cond[soe], drawn, scale)
            cond = cond.clone()
            cond[soe] = explored
            for k, i in enumerate(soe):
                eps[i] = drawn[k : k + 1]
        actions = torch.cat(
            [torch.randn((1, self.horizon, self.action_dim), generator=g, device=cond.device) for g in generators]
        )
        self.scheduler.set_timesteps(self.num_inference_steps)
        steps = self.scheduler.config.num_train_timesteps
        for t in self.scheduler.timesteps:
            c = cond
            if sime:
                c = cond.clone()
                for i in sime:
                    noise = torch.randn((1, cond.shape[1]), generator=generators[i], device=cond.device)
                    c[i : i + 1] = sime_condition(cond[i : i + 1], t, scales[i], noise, steps)
            c = self._with_indicator(c)
            actions = self.scheduler.step(self.unet(actions, t, c), t, actions, generator=list(generators)).prev_sample
        return actions, eps

    @torch.no_grad()
    def sample_from_cond(self, cond, explore=None, scale=None, eps=None):
        """``sample_actions`` from the observation encoder's output (B, cond_dim), e.g. one recorded
        in an episode (``last_cond``): the same chunks for the same random state."""
        self.last_eps = None
        self.last_cond = cond  # the observation encoder's output, before any exploration
        if explore == "soe":
            drawn = torch.randn((cond.shape[0], self.latent_dim), device=cond.device, dtype=cond.dtype)
            eps = drawn if eps is None else torch.as_tensor(eps).to(drawn).reshape(drawn.shape)
            self.last_eps = eps
            cond = self.exploration.explore(cond, eps, scale)
        elif explore not in (None, "sime"):
            raise ValueError(f"unknown exploration {explore!r}")
        elif eps is not None:
            raise ValueError("a given eps needs the soe exploration path")
        actions = torch.randn((cond.shape[0], self.horizon, self.action_dim), device=cond.device, dtype=cond.dtype)
        self.scheduler.set_timesteps(self.num_inference_steps)
        steps = self.scheduler.config.num_train_timesteps
        for t in self.scheduler.timesteps:
            c = cond
            if explore == "sime":
                c = sime_condition(cond, t, scale, steps=steps)
            c = self._with_indicator(c)
            actions = self.scheduler.step(self.unet(actions, t, c), t, actions).prev_sample
        return actions
