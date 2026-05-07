import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from timm.models.layers import trunc_normal_

from .vision_transformer_layers import DropoutPatchMerger
from .loss import HardNegativeNLLLoss


class ImageSimilarity(nn.Module):
    def __init__(self, embed_dim=768, drop_rate=0.3):
        super().__init__()
        self.embed_dim = embed_dim
        
        self.dropout_patch_merger = DropoutPatchMerger(in_dim=embed_dim, out_dim=embed_dim, num_tokens_out=1)
        self.proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.loss_fn = HardNegativeNLLLoss()
        
        self.apply(self._init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'dropout_patch_merger', 'proj'}

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
        elif isinstance(m, nn.Parameter):
            trunc_normal_(m, std=.02, a=-.02, b=.02)

    def forward(self, x):
        x1, x2 = self.dropout_patch_merger(x)
        x1 = self.proj(x1)
        x2 = self.proj(x2)

        return self.loss_fn(x1, x2)