from matplotlib.pyplot import grid
from requests import patch
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import numpy as np

from timm.models.layers.helpers import to_3tuple
from lib.networks.patch_embed_layers import PatchEmbed3D, build_3d_sincos_position_embedding, build_1d_sincos_position_embedding

from lib import networks

import time


class CnptMMViT3D(nn.Module):
    def __init__(self, args):
        super().__init__()
        self.args = args
        input_size = to_3tuple(args.input_size)
        patch_size = to_3tuple(args.patch_size)
        self.input_size = input_size
        self.patch_size = patch_size
        
        encoder = getattr(networks, 'ViT')
        concept_decoder = getattr(networks, 'ConceptDecoder')
        clinical_encoder = getattr(networks, 'ClinicalEncoder')
        MM_encoder = getattr(networks, 'MMEncoder')
        decoder = getattr(networks, 'MLPDecoder')
        
        encoder_embed_dim = 768
        encoder_depth = 12
        encoder_num_heads = 12
        encoder_adapted_size = 16
        self.encoder = encoder(img_size=input_size,
                               patch_size=args.patch_size,
                               in_chans=args.in_chans,
                               embed_dim=encoder_embed_dim,
                               depth=encoder_depth,
                               num_heads=encoder_num_heads,
                               adapted_size=encoder_adapted_size,
                               drop_path_rate=args.drop_path,
                               embed_layer=PatchEmbed3D,
                               use_learnable_pos_emb=True,
                               return_hidden_states=False,
                               return_cls_token=False,
                               pos_embed_builder=build_3d_sincos_position_embedding,
        )
        
        concept_decoder_num_concept = 4
        concept_decoder_concept_list = [3, 3, 2]
        concept_decoder_depth = 4
        concept_decoder_embed_dim = 384
        self.concept_decoder = concept_decoder(img_size=input_size,
                                                patch_size=args.patch_size,
                                                embed_dim=concept_decoder_embed_dim,
                                                num_concept=concept_decoder_num_concept,
                                                concept_list=concept_decoder_concept_list,
                                                depth=concept_decoder_depth,
        )
        
        clinical_encoder_depth = 4
        clinical_encoder_length = np.sum(concept_decoder_concept_list) + 5
        clinical_encoder_num_latents = 128
        clinical_encoder_embed_dim = 384
        self.clinical_encoder = clinical_encoder(depth=clinical_encoder_depth,
                                                 length=clinical_encoder_length,
                                                 num_latents=clinical_encoder_num_latents,
                                                 embed_dim=clinical_encoder_embed_dim,
                                                 encoder_embed_dim=concept_decoder_embed_dim,
                                                 pos_embed_builder=build_1d_sincos_position_embedding,
                                                 use_concept=True,
        )
        
        mm_modality_embedding = False
        mm_encoder_depth = 6
        mm_encoder_num_heads = 8
        mm_encoder_embed_dim = 384
        self.mm_encoder = MM_encoder(vision_length=self.encoder.patch_embed.num_patches,
                                     clinical_length=clinical_encoder_num_latents,
                                     modality_embedding=mm_modality_embedding,
                                     embed_dim=mm_encoder_embed_dim,
                                     depth=mm_encoder_depth,
                                     num_heads=mm_encoder_num_heads,
                                     pos_embed_builder=build_1d_sincos_position_embedding,
        )
        
        self.decoder = decoder(num_classes=args.num_classes,
                               embed_dim=mm_encoder_embed_dim,
        )
    
    def get_num_layers(self):
        return {'encoder': self.encoder.get_num_layers(),
                'clinical_encoder': self.clinical_encoder.get_num_layers(), 
                'mm_encoder': self.mm_encoder.get_num_layers()}
    
    @torch.jit.ignore
    def no_weight_decay(self):
        total_set = set()
        module_prefix_dict = {self.encoder: 'encoder',
                              self.concept_decoder: 'concept_decoder',
                              self.clinical_encoder: 'clinical_encoder',
                              self.mm_encoder: 'mm_encoder',
                              self.decoder: 'decoder'}
        for module, prefix in module_prefix_dict.items():
            if hasattr(module, 'no_weight_decay'):
                for name in module.no_weight_decay():
                    total_set.add(f'{prefix}.{name}')
        # print(f"{total_set} will skip weight decay")
        return total_set
    
    def forward(self, x_in, clinical_x_in, intervention_idx=None, train=False, time_meters=None):
        """
        x_in in shape of [BCHWD]
        """
        s_time = time.perf_counter()
        x, hidden_states = self.encoder(x_in, time_meters=time_meters)
        if time_meters is not None:
            torch.cuda.synchronize()
            time_meters['enc'].append(time.perf_counter() - s_time)
        
        
        s_time = time.perf_counter()
        c_embs, c_preds = self.concept_decoder(x, clinical_x_in, intervention_idx, train)
        clinical_x_in['who_grade'] = c_embs[0].detach()
        clinical_x_in['group'] = c_embs[1].detach()
        clinical_x_in['idh'] = c_embs[2].detach()
        # clinical_x_in['mgmt'] = c_embs[3].detach()
        if time_meters is not None:
            torch.cuda.synchronize()
            time_meters['concept_dec'].append(time.perf_counter() - s_time)
        
        s_time = time.perf_counter()
        clinical_x = self.clinical_encoder(clinical_x_in)
        if time_meters is not None:
            torch.cuda.synchronize()
            time_meters['clinical_enc'].append(time.perf_counter() - s_time)

        s_time = time.perf_counter()
        x = self.mm_encoder(x, clinical_x)
        if time_meters is not None:
            torch.cuda.synchronize()
            time_meters['mm_enc'].append(time.perf_counter() - s_time)
        
        s_time = time.perf_counter()
        logits = self.decoder(x)
        if time_meters is not None:
            torch.cuda.synchronize()
            time_meters['dec'].append(time.perf_counter() - s_time)

        return logits, c_preds
    
    def encode(self, x_in, clinical_x_in, intervention_idx=None, train=False, time_meters=None):
        x, hidden_states = self.encoder(x_in, time_meters=time_meters)
        c_embs, c_preds = self.concept_decoder(x, clinical_x_in, intervention_idx, train)
        clinical_x_in['who_grade'] = c_embs[0]
        clinical_x_in['group'] = c_embs[1]
        clinical_x_in['idh'] = c_embs[2]
        # clinical_x_in['mgmt'] = c_embs[3]
        clinical_x = self.clinical_encoder(clinical_x_in)
        x = self.mm_encoder(x, clinical_x)
        return x, c_preds
    
    def get_image_selfattention(self, x_in, clinical_x_in, intervention_idx=None, train=False, time_meters=None):
        attn = self.encoder.get_last_selfattention(x_in)
        return attn
    
    def get_mm_selfattention(self, x_in, clinical_x_in, intervention_idx=None, train=False, time_meters=None):
        x, hidden_states = self.encoder(x_in)
        c_embs, c_preds = self.concept_decoder(x, clinical_x_in, intervention_idx, train)
        clinical_x_in['who_grade'] = c_embs[0]
        clinical_x_in['group'] = c_embs[1]
        clinical_x_in['idh'] = c_embs[2]
        # clinical_x_in['mgmt'] = c_embs[3]
        clinical_x = self.clinical_encoder(clinical_x_in)
        attn = self.mm_encoder.get_last_selfattention(x, clinical_x)
        return attn
        
    
    def get_table_selfattention(self, x_in, clinical_x_in, intervention_idx=None, train=False, time_meters=None):
        x, hidden_states = self.encoder(x_in)
        c_embs, c_preds = self.concept_decoder(x, clinical_x_in, intervention_idx, train)
        clinical_x_in['who_grade'] = c_embs[0]
        clinical_x_in['group'] = c_embs[1]
        clinical_x_in['idh'] = c_embs[2]
        # clinical_x_in['mgmt'] = c_embs[3]
        attn = self.clinical_encoder.get_last_selfattention(clinical_x_in)
        return attn
        