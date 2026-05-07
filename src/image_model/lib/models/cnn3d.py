from matplotlib.pyplot import grid
from requests import patch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import numpy as np

from timm.models.layers.helpers import to_3tuple
from lib.networks.patch_embed_layers import PatchEmbed3D, build_3d_sincos_position_embedding
from lib import networks

# import sys
# sys.path.append('..')
import time


class CNN3D(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        input_size = to_3tuple(args.input_size)
        patch_size = to_3tuple(args.patch_size)
        self.input_size = input_size
        self.patch_size = patch_size
        
        encoder = getattr(networks, 'se_resnext50')
        decoder = getattr(networks, 'MLPDecoder')
        
        self.encoder = encoder(in_channels=args.in_chans,
                               spatial_dims=3,
                               num_classes=1,
        )
        self.decoder = decoder(num_classes=args.num_classes,
                               embed_dim=2048,
        )
    
    def get_num_layers(self):
        return {'encoder': 8}

    @torch.jit.ignore
    def no_weight_decay(self):
        total_set = set()
        module_prefix_dict = {self.encoder: 'encoder',
                              self.decoder: 'decoder'}
        for module, prefix in module_prefix_dict.items():
            if hasattr(module, 'no_weight_decay'):
                for name in module.no_weight_decay():
                    total_set.add(f'{prefix}.{name}')
        # print(f"{total_set} will skip weight decay")
        return total_set
    
    def forward(self, x_in, condition=None, time_meters=None):
        """
        x_in in shape of [BCHWD]
        """
        s_time = time.perf_counter()
        x = self.encoder(x_in)
        if len(x.size()) == 3:
            if x.size(1) == 1:
                x = x.squeeze(1)
            else:
                x = x.mean(dim=1)
                
        if time_meters is not None:
            torch.cuda.synchronize()
            time_meters['enc'].append(time.perf_counter() - s_time)
            
        s_time = time.perf_counter()
        logits = self.decoder(x)
        if time_meters is not None:
            torch.cuda.synchronize()
            time_meters['dec'].append(time.perf_counter() - s_time)
        return logits
    
    def encode(self, x_in, condition=None, time_meters=None):
        x = self.encoder(x_in)
        if len(x.size()) == 3:
            if x.size(1) == 1:
                x = x.squeeze(1)
            else:
                x = x.mean(dim=1)
        return x
    