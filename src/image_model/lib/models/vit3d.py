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


class ViT3D(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        input_size = to_3tuple(args.input_size)
        patch_size = to_3tuple(args.patch_size)
        self.input_size = input_size
        self.patch_size = patch_size
        
        encoder = getattr(networks, 'ViT')
        decoder = getattr(networks, 'MLPDecoder')
        
        encoder_embed_dim = 768
        encoder_depth = 12
        encoder_num_heads = 12
        self.encoder = encoder(img_size=input_size,
                               patch_size=args.patch_size,
                               in_chans=args.in_chans,
                               embed_dim=encoder_embed_dim,
                               depth=encoder_depth,
                               num_heads=encoder_num_heads,
                               drop_path_rate=args.drop_path,
                               embed_layer=PatchEmbed3D,
                               use_learnable_pos_emb=True,
                               return_hidden_states=False,
                               return_cls_token=False,
                               pos_embed_builder=build_3d_sincos_position_embedding,
        )
        self.decoder = decoder(num_classes=args.num_classes,
                               embed_dim=encoder_embed_dim,
        )
    
    def get_num_layers(self):
        return {'encoder': self.encoder.get_num_layers()}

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
        x, hidden_states = self.encoder(x_in, time_meters=time_meters)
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
        x, hidden_states = self.encoder(x_in, time_meters=time_meters)
        if len(x.size()) == 3:
            if x.size(1) == 1:
                x = x.squeeze(1)
            else:
                x = x.mean(dim=1)
        return x
    
    def encode_image(self, x_in, condition=None, time_meters=None):
        x, hidden_states = self.encoder(x_in, time_meters=time_meters)
        if len(x.size()) == 3:
            if x.size(1) == 1:
                x = x.squeeze(1)
            else:
                x = x.mean(dim=1)
        return x
    
    def get_image_selfattention(self, x_in, condition=None):
        attn = self.encoder.get_last_selfattention(x_in)
        return attn
    