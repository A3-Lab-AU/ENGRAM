import torch

from methods.base import TTAMethod
from methods.prompt_dpcore import DPCore
from methods.vpt import PromptViT
from utils.registry import ADAPTATION_REGISTRY


@ADAPTATION_REGISTRY.register()
class Prompt(TTAMethod):
    """Visual prompt tuning with the source-statistics alignment objective of DPCore."""
    def __init__(self, cfg, model, num_classes):
        super().__init__(cfg, model, num_classes)
        self.lamda = cfg.DPCORE.LAMDA

        # same cached source statistics as DPCore and Prompt_ReservoirTTA
        DPCore.obtain_src_stat(self, cfg.DATA_DIR, cfg.DPCORE.SRC_NUM_SAMPLES)
        self.src_std, self.src_mean = (stat.to(self.device) for stat in self.train_info)

    def decorate_model(self, model):
        return PromptViT(model, self.cfg.DPCORE.NUM_PROMPTS).to(self.device)

    @torch.enable_grad()
    def forward_and_adapt(self, x):
        features = self.model.forward_features(x[0])
        outputs = self.model.vit.forward_head(features)
        if features.shape[0] == 1:
            # the feature statistics of a single sample are undefined
            return outputs

        batch_std, batch_mean = torch.std_mean(features[:, 0], dim=0)
        loss = self.lamda * torch.norm(batch_std - self.src_std, p=2) + torch.norm(batch_mean - self.src_mean, p=2)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        return outputs

    def collect_params(self):
        return [self.model.prompts], ["prompts"]

    def configure_model(self):
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.prompts.requires_grad_(True)
