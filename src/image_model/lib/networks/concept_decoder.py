import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_explain as te

from functools import partial

from timm.models.vision_transformer import Block
from timm.models.layers import trunc_normal_

from .vision_transformer_layers import PatchMerger
from .multilabel_concept_embedding import ConceptEmbedding, MultilabelConceptEmbedding, MyConceptEmbedding


class ConceptDecoder(nn.Module):
    def __init__(self, img_size=224, patch_size=16, embed_dim=768, num_concept=4, concept_list=[3, 3, 2], 
                 depth=6, num_heads=8, mlp_ratio=4., qkv_bias=True, 
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0., 
                 norm_layer=None, act_layer=None, pos_embed_builder=None):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_concept = len(concept_list)
        self.concept_list = concept_list
        # self.intervention_idxs = [range(concept_list[i]) for i in range(num_concept)]
        
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        act_layer = nn.GELU

        # self.concept_tokens = nn.Parameter(torch.zeros(1, num_concept, embed_dim))
        self.num_tokens = 256

        self.translator = PatchMerger(in_dim=embed_dim*2, out_dim=embed_dim, num_tokens_out=self.num_tokens)
        
        if pos_embed_builder is None:
            self.pos_embed = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))            
        else:
            self.pos_embed = pos_embed_builder(self.num_tokens, embed_dim, num_tokens=0)
        self.pos_drop = nn.Dropout(p=drop_rate)
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        
        
        self.concept_decoders = torch.nn.ModuleList([
            MyConceptEmbedding(embed_dim, concept_list[idx], embed_dim, training_intervention_prob=0.25) for idx in range(self.num_concept)
        ])

        # self.concept_decoders = torch.nn.ModuleList([
        #     MultilabelConceptEmbedding(embed_dim, concept_list[idx], embed_dim, training_intervention_prob=0.25) for idx in range(num_concept)
        # ])

        self.apply(self._init_weights)
        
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
            
    # @torch.jit.ignore
    # def no_weight_decay(self):
    #     return {'pos_embed', 'age_embed', 'gender_embed', 'who_grade_embed', 'group_embed', 'idh_embed', 'mgmt_embed', 'eor_embed', 'kps_embed'}

    def individual_intervention_forward(self, concept_decoder, x_emb, clinical_x_in, intervention_idx, idx):
        batch_size = x_emb.size(0)
        c_emb, c_pred = [], []
        for batch_idx in range(batch_size):
            if intervention_idx[batch_idx][idx] == 1:
                c_m, c_p = concept_decoder(x_emb[batch_idx].unsqueeze(0), c=clinical_x_in[idx][batch_idx].unsqueeze(0), intervention_idxs=self.intervention_idxs[idx])
            else:
                c_m, c_p = concept_decoder(x_emb[batch_idx].unsqueeze(0))
            c_emb.append(c_m)
            c_pred.append(c_p)

        c_emb = torch.cat(c_emb, dim=0)
        c_pred = torch.cat(c_pred, dim=0)
        return c_emb, c_pred

    def forward_features(self, x):
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        return x

    def forward(self, x, clinical_x_in=None, intervention_idx=None, train=False, mask=None):
        x = self.translator(x)

        # concept_tokens = self.concept_tokens.expand(x.shape[0], -1, -1)
        
        # x = torch.cat((concept_tokens, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)

        x = self.forward_features(x)
        
        b, t, d, device, dtype = *x.shape, x.device, x.dtype
        if isinstance(clinical_x_in, dict):
            concept_x = [clinical_x_in[k] if torch.all(clinical_x_in[k] >= 0) else torch.zeros(clinical_x_in[k].shape[0], self.concept_list[idx]).to(device, dtype) for idx, k in enumerate(['who_grade_label', 'group_label', 'idh_label'])]
        #     concept_x = [F.one_hot(clinical_x_in[k], num_classes=self.concept_list[idx]).float() if torch.all(clinical_x_in[k] >= 0) else torch.zeros(clinical_x_in[k].shape[0], self.concept_list[idx]).to(device, dtype) for idx, k in enumerate(['who_grade_label', 'group_label', 'idh_label', 'mgmt_label'])]
        
        intervention_idx = [None]*self.num_concept if intervention_idx is None else intervention_idx.transpose(0, 1)
        c_embs, c_preds = [], []
        for idx, concept_decoder in enumerate(self.concept_decoders):
            c_emb, c_pred = concept_decoder(x, intervention_idxs=intervention_idx[idx], c=concept_x[idx], train=train)
            c_embs.append(c_emb)
            c_preds.append(c_pred)
        return c_embs, c_preds