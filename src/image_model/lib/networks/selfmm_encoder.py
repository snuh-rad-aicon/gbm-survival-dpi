import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from functools import partial

from .vision_transformer_layers import Block, CondBlock, AttentionLayer
# from timm.models.vision_transformer import Block
from timm.models.layers import trunc_normal_

from .vision_transformer_layers import PatchMerger


class SelfMMEncoder(nn.Module):
    def __init__(self, vision_length, clinical_length, modality_embedding=False, embed_dim=768, depth=12,
                 num_heads=12, mlp_ratio=4., qkv_bias=True, 
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., 
                 norm_layer=None, act_layer=None, pos_embed_builder=None):
        super().__init__()
        self.modality_embedding = modality_embedding
        self.embed_dim = embed_dim
        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU
        
        self.translator = PatchMerger(in_dim=embed_dim*2, out_dim=embed_dim, num_tokens_out=clinical_length)
        total_length = clinical_length + clinical_length
        
        if pos_embed_builder is None:
            self.pos_embed = nn.Parameter(torch.zeros(1, total_length, embed_dim))
            self.x_pos_embed = nn.Parameter(torch.zeros(1, clinical_length, embed_dim))
            self.c_pos_embed = nn.Parameter(torch.zeros(1, clinical_length, embed_dim))
        else:
            self.pos_embed = pos_embed_builder(total_length, embed_dim, num_tokens=0)
            self.x_pos_embed = pos_embed_builder(clinical_length, embed_dim, num_tokens=0)
            self.c_pos_embed = pos_embed_builder(clinical_length, embed_dim, num_tokens=0)
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            AttentionLayer(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, proj_drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
            for i in range(depth)])
        self.x_blocks = nn.ModuleList([
            AttentionLayer(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, proj_drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
            for i in range(depth)])
        self.c_blocks = nn.ModuleList([
            AttentionLayer(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, proj_drop=drop_rate,
                attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
            for i in range(depth)])
        self.f_post = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            norm_layer(embed_dim),
        )
        
        self.apply(self._init_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}
        
        # # set all the parameters in the model to not have weight decay
        # no_decay_params = set()
        # for k, v in self.named_parameters():
        #     no_decay_params.add(k)
        # return no_decay_params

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

    def get_num_layers(self):
        return len(self.blocks)

    def forward(self, x, clinical_x):
        x = self.translator(x)
        
        x = torch.cat([x, clinical_x], dim=1)
        x = x + self.pos_embed
        for blk in self.blocks:
            x = blk(x)
        x, c = x[:, :clinical_x.shape[1]], x[:, clinical_x.shape[1]:]
        
        x = x + self.x_pos_embed
        c = c + self.c_pos_embed
        for i, (x_blk, c_blk) in enumerate(zip(self.x_blocks, self.c_blocks)):
            x = x_blk(x)
            c = c_blk(c)
            
        x = self.f_post(x)
        c = self.f_post(c)
            
        x = torch.mean(x, dim=1)
        c = torch.mean(c, dim=1)
        
        emb = torch.cat([x, c], dim=1)
        return emb
    
    def get_last_selfattention(self, x, clinical_x):
        x = self.translator(x)

        if self.modality_embedding:
            x = x + self.vision_embed
            clinical_x = clinical_x + self.clinical_embed
        
        x = torch.cat([x, clinical_x], dim=1)
        
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        
        for i, blk in enumerate(self.blocks):
            if i < len(self.blocks) - 1:
                x = blk(x)
            else:
                attn = blk(x, return_attn = True)
                
        return attn
    
        