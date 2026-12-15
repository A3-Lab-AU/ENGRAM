"""
ENGRAM: associative recall for prolonged test-time adaptation.
A style key reads a combination of shared parameter-adjustment directions before the host update;
an error-correcting write and a compensating residual store the completed adaptation afterwards.
"""

import os
import math
import uuid
import logging

import torch
import torch.nn as nn

from datasets.data_loading import get_source_loader
from methods.eata import EATA
from methods.prompt import Prompt
from methods.reservoirtta_utils import StyleExtractor
from methods.roid import ROID
from methods.sar import SAR
from methods.tent import Tent
from utils.registry import ADAPTATION_REGISTRY

logger = logging.getLogger(__name__)

VAR_FLOOR = 1e-8     # floor on channel variances before the logarithm
STD_FLOOR = 1e-6     # a coordinate with a source standard deviation up to this floor is left out of the key
NORM_FLOOR = 1e-12   # a standardised descriptor below this norm falls back to a fixed key


class StyleKey(nn.Module):
    """Unit-norm batch key from source-standardised VGG-19 log-variance statistics."""
    def __init__(self, cfg, device):
        super().__init__()
        # building the encoder draws from the global generator; restore it to keep the random stream of the host
        rng_state = torch.get_rng_state()
        self.extractor = StyleExtractor(style_idx=cfg.ENGRAM.STYLE_IDX, style_format="LOGVAR").to(device)
        torch.set_rng_state(rng_state)

        mean, std = self.calibrate(cfg, device)
        assert torch.isfinite(mean).all() and torch.isfinite(std).all(), "Non-finite source statistics of the style key"
        # a channel that is constant on the source data has no scale: divided by a floor, it would dominate the key
        constant = std <= STD_FLOOR
        assert not constant.all(), "The source descriptors do not vary (does one batch hold all source images?)"
        if constant.any():
            logger.warning(f"Leaving {constant.sum().item()} constant coordinate(s) out of the style key")
        self.register_buffer("mean", mean.to(device))
        self.register_buffer("std", std.masked_fill(constant, float("inf")).to(device))
        self.register_buffer("fallback", torch.zeros_like(self.mean))
        self.fallback[0] = 1.

    @property
    def dim(self):
        return self.mean.numel()

    @torch.no_grad()
    def forward(self, x):
        z = (self.descriptor(x) - self.mean) / self.std
        norm = z.norm()
        if not torch.isfinite(norm) or norm < NORM_FLOOR:
            logger.warning("Degenerate style descriptor, using the fallback key")
            return self.fallback
        return z / norm

    def descriptor(self, x):
        descriptor = self.extractor(x.float())[0].clamp_min(math.log(VAR_FLOOR))
        self.extractor.features.clear()   # release the hooked activations
        return descriptor

    @torch.no_grad()
    def calibrate(self, cfg, device):
        """Mean and std of source batch descriptors, cached so that matched runs share them."""
        dataset_name = cfg.CORRUPTION.DATASET
        source_name = "imagenet" if dataset_name == "ccc" else dataset_name.split("_")[0]
        if cfg.MODEL.CKPT_PATH:
            # the source domain depends on the checkpoint
            source_name += "-" + os.path.splitext(os.path.basename(cfg.MODEL.CKPT_PATH))[0]
        batch_size, seed = cfg.TEST.BATCH_SIZE, cfg.ENGRAM.CALIB_SEED
        num_samples, num_desc = cfg.ENGRAM.SOURCE_SAMPLES, cfg.ENGRAM.DESCRIPTORS
        fname = "{}_idx{}_bs{}_n{}_d{}_seed{}.pth".format(
            source_name, "-".join(map(str, cfg.ENGRAM.STYLE_IDX)), batch_size, num_samples, num_desc, seed)
        path = os.path.join(cfg.CKPT_DIR, "engram", fname)
        if os.path.isfile(path):
            stats = torch.load(path, map_location="cpu")
            return stats["mean"], stats["std"]

        # a private generator keeps the calibration identical across runs and leaves the global streams untouched
        rng = torch.Generator().manual_seed(seed)
        dataset, _ = get_source_loader(dataset_name=dataset_name,
                                       data_root_dir=cfg.DATA_DIR,
                                       batch_size=batch_size,
                                       train_split=dataset_name not in ["imagenet_c", "ccc"])
        indices = torch.randperm(len(dataset), generator=rng)[:num_samples]
        loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices.tolist()),
                                             batch_size=batch_size,
                                             num_workers=min(cfg.SOURCE.NUM_WORKERS, os.cpu_count()),
                                             generator=rng)

        # every image passes the encoder once; batch variances are recombined from per-image channel moments
        sums, squares = [], []
        for data in loader:
            self.extractor(data[0].to(device))
            feats = [self.extractor.features[idx] for idx in self.extractor.style_idx]
            sums.append(torch.cat([f.sum(dim=(2, 3), dtype=torch.float64) for f in feats], dim=1).cpu())
            squares.append(torch.cat([f.double().square_().sum(dim=(2, 3)) for f in feats], dim=1).cpu())
        sums, squares = torch.cat(sums), torch.cat(squares)
        pixels = torch.cat([torch.full((f.shape[1],), f.shape[2] * f.shape[3], dtype=torch.float64) for f in feats])
        self.extractor.features.clear()

        # batches are drawn like in a shuffled loader over the source images, including the last partial batch
        descriptors = []
        while len(descriptors) < num_desc:
            for batch in torch.randperm(len(sums), generator=rng).split(batch_size):
                n = len(batch) * pixels
                mean = sums[batch].sum(0) / n
                var = (squares[batch].sum(0) - n * mean.square()) / (n - 1)
                descriptors.append(var.clamp_min(VAR_FLOOR).log())
        descriptors = torch.stack(descriptors[:num_desc])
        mean, std = descriptors.mean(0).float(), descriptors.std(0).float()

        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp_path = f"{path}.{uuid.uuid4().hex}"
        torch.save({"mean": mean, "std": std}, tmp_path)
        os.replace(tmp_path, path)
        logger.info(f"Calibrated the style key on {len(sums)} source images and {num_desc} batch descriptors: {path}")
        return mean, std


class EngramMemory:
    """Associative memory of parameter adjustments with full residual carry-over and append-only growth.

    U holds orthonormal adjustment directions and M maps a unit key to their coefficients. The working
    residual delta carries the part of the last completed adaptation that the read does not reproduce,
    so that phi_src + U M k + delta equals the host parameters after every write.
    """
    def __init__(self, params, key_dim, beta=0.1, rank_max=64, growth_thr=0.25, growth_ema=0.9, growth_min=10,
                 carry="full"):
        assert carry in ["full", "gate", "none"], f"Unknown carry policy: {carry}"
        assert 0 <= growth_ema < 1, "The growth averaging factor has to be in [0, 1)"
        self.params = list(params)
        self.beta = beta
        self.rank_max = rank_max
        self.growth_thr = growth_thr
        self.growth_ema = growth_ema
        self.growth_min = growth_min
        self.carry = carry

        self.src = self.flatten()
        self.U = self.src.new_zeros(self.src.numel(), 0)
        self.M = self.src.new_zeros(0, key_dim)
        self.delta = torch.zeros_like(self.src)
        self.rho = torch.zeros_like(self.src)   # smoothed adjustment outside the basis
        self.count = 0                          # batches since the last appended direction
        self.prev_key = None

    @property
    def rank(self):
        return self.U.shape[1]

    def flatten(self):
        return torch.cat([p.detach().reshape(-1) for p in self.params])

    def install(self, phi):
        offset = 0
        for p in self.params:
            p.copy_(phi[offset:offset + p.numel()].view_as(p))
            offset += p.numel()

    def reject(self, v):
        """Component of v outside the span of the basis."""
        return v - self.U @ (self.U.T @ v)

    @torch.no_grad()
    def read(self, key):
        """Install phi_src + U M k + delta in the host's parameter tensors."""
        adjustment = self.U @ (self.M @ key)
        if self.carry == "full":
            adjustment += self.delta
        elif self.carry == "gate" and self.prev_key is not None:
            adjustment += torch.dot(self.prev_key, key).clamp(0, 1).square() * self.delta
        self.install(self.src + adjustment)

    @torch.no_grad()
    def write(self, key):
        """Store the completed adaptation with a delta-rule write and recompute the residual."""
        y = self.flatten() - self.src
        if not torch.isfinite(y).all():
            # a diverged host is carried by the residual alone, so that the memory survives a later reset
            self.delta = y - self.U @ (self.M @ key)
            return

        error = self.U.T @ y - self.M @ key
        self.M += self.beta * torch.outer(error, key)
        self.delta = y - self.U @ (self.M @ key)
        self.grow(y)
        self.prev_key = key

    def grow(self, y):
        self.rho.mul_(self.growth_ema).add_(self.reject(self.delta), alpha=1 - self.growth_ema)
        self.count += 1
        z = self.reject(self.rho) / (1 - self.growth_ema ** self.count)
        if (self.count < self.growth_min or self.rank >= min(self.rank_max, y.numel())
                or z.norm() <= self.growth_thr * y.norm()):
            return

        # a candidate at the level of rounding errors is numerically zero and discarded
        z = self.reject(z)
        norm = z.norm()
        eps = torch.finfo(z.dtype).eps
        if norm > max(eps, eps ** 0.5 * max(y.norm(), self.delta.norm())):
            # a zero coefficient row leaves every existing read unchanged
            self.U = torch.cat([self.U, (z / norm).unsqueeze(1)], dim=1)
            self.M = torch.cat([self.M, self.M.new_zeros(1, self.M.shape[1])], dim=0)
            self.rho.zero_()
            self.count = 0
            logger.info(f"ENGRAM basis rank: {self.rank}")


class Engram:
    """Plug-in that wraps the batch transition of a host TTA method with a memory read and write.

    Use as a mixin placed before the host class. The host keeps its objective, optimizer, prediction
    and auxiliary state; only its adapted parameters are read from and written to the memory.
    """
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        self.style_key = StyleKey(cfg, self.device)
        self.memory = EngramMemory(self.params, self.style_key.dim,
                                   beta=cfg.ENGRAM.BETA,
                                   rank_max=cfg.ENGRAM.RANK_MAX,
                                   growth_thr=cfg.ENGRAM.GROWTH_THR,
                                   growth_ema=cfg.ENGRAM.GROWTH_EMA,
                                   growth_min=cfg.ENGRAM.GROWTH_MIN,
                                   carry=cfg.ENGRAM.CARRY)
        self.frozen = False
        logger.info(f"ENGRAM memory over {self.memory.src.numel():,} adapted coordinates "
                    f"with {self.style_key.dim}-dimensional keys")

    def forward(self, x):
        imgs = x[0] if isinstance(x, list) else x
        key = self.style_key(imgs).to(self.memory.src)
        self.memory.read(key)
        if self.frozen:
            with torch.no_grad():
                return self.model(imgs)

        # the write follows the complete host transition, including resets and weight averaging
        outputs = super().forward(x)
        self.memory.write(key)
        return outputs

    def freeze(self):
        """Stop host updates, writes and growth: predictions are the model output at phi_src + U M k."""
        self.memory.delta.zero_()
        self.frozen = True


@ADAPTATION_REGISTRY.register()
class Tent_ENGRAM(Engram, Tent):
    pass


@ADAPTATION_REGISTRY.register()
class EATA_ENGRAM(Engram, EATA):
    pass


@ADAPTATION_REGISTRY.register()
class SAR_ENGRAM(Engram, SAR):
    pass


@ADAPTATION_REGISTRY.register()
class ROID_ENGRAM(Engram, ROID):
    pass


@ADAPTATION_REGISTRY.register()
class Prompt_ENGRAM(Engram, Prompt):
    pass
