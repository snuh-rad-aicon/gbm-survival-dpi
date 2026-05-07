
# Import necessary libraries
import torch
from torch import nn, einsum
from einops import rearrange, repeat
from einops.layers.torch import Reduce
from functools import wraps
from functools import partial

# Import necessary libraries from timm
from timm.models.vision_transformer import Block
from timm.models.layers import Mlp, DropPath
from timm.models.vision_transformer import LayerScale

from .conditional_modules import EmbedFC
from .perceiver_layers import Perceiver_Blcok
from timm.models.layers import trunc_normal_


# main class

class ClinicalEncoder(nn.Module):
    def __init__(
        self,
        *,
        depth,
        length = 8,
        num_latents = 64,
        embed_dim = 128,
        encoder_embed_dim = 384,
        cross_heads = 1,
        num_heads = 4,
        mlp_ratio = 4.,
        qkv_bias = True,
        drop_rate=0., 
        attn_drop_rate=0., 
        drop_path_rate=0., 
        cross_dim_head = 32,
        embed_dim_head = 32,
        attn_dropout = 0.,
        ff_dropout = 0.,
        weight_tie_layers = False,
        fourier_encode_data = True,
        self_per_cross_attn = 1,
        pos_embed_builder = None,
        use_concept = False,
    ):
        """The shape of the final attention mechanism will be:
        depth * (cross attention -> self_per_cross_attn * self attention)
        Args:
          num_freq_bands: Number of freq bands, with original value (2 * K + 1)
          depth: Depth of net.
          max_freq: Maximum frequency, hyperparameter depending on how
              fine the data is.
          freq_base: Base for the frequency
          length: Number of channels for each token of the input.
          input_axis: Number of axes for input data (2 for images, 3 for video)
          num_latents: Number of latents, or induced set points, or centroids.
              Different papers giving it different names.
          embed_dim: Latent dimension.
          cross_heads: Number of heads for cross attention. Paper said 1.
          num_heads: Number of heads for latent self attention, 8.
          cross_dim_head: Number of dimensions per cross attention head.
          embed_dim_head: Number of dimensions per latent self attention head.
          attn_dropout: Attention dropout
          ff_dropout: Feedforward dropout
          weight_tie_layers: Whether to weight tie layers (optional).
          fourier_encode_data: Whether to auto-fourier encode the data, using
              the input_axis given. defaults to True, but can be turned off
              if you are fourier encoding the data yourself.
          self_per_cross_attn: Number of self attention blocks per cross attn.
        """
        super().__init__()
        self.use_concept = use_concept
        
        norm_layer = partial(nn.LayerNorm, eps=1e-6)
        act_layer = nn.GELU
        
        self.age_embed = EmbedFC(5, embed_dim)
        self.gender_embed = nn.Embedding(2, embed_dim)
        if self.use_concept:
            self.who_grade_fc = nn.Linear(encoder_embed_dim, embed_dim)
            self.group_fc = nn.Linear(encoder_embed_dim, embed_dim)
            self.idh_fc = nn.Linear(encoder_embed_dim, embed_dim)
        else:
            self.who_grade_embed = nn.Embedding(3, embed_dim)
            self.group_embed = nn.Embedding(3, embed_dim)
            self.idh_embed = nn.Embedding(2, embed_dim)
        self.mgmt_embed = nn.Embedding(2, embed_dim)
        self.eor_embed = nn.Embedding(3, embed_dim)
        self.kps_embed = nn.Embedding(6, embed_dim)
        
        if pos_embed_builder is None:
            self.pos_embed = nn.Parameter(torch.randn(1, length, embed_dim))
        else:
            self.pos_embed = pos_embed_builder(length, embed_dim, num_tokens=0)
        
        self.latents = nn.Parameter(torch.randn(num_latents, embed_dim))
        
        
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]  # stochastic depth decay rule
        # self.blocks = nn.ModuleList([
        #     Block(
        #         dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
        #         drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
        #     for i in range(depth)])
        self.blocks = nn.ModuleList([
            Perceiver_Blcok(
                dim = embed_dim,
                num_heads = num_heads,
                cross_heads = cross_heads,
                dim_head = embed_dim_head,
                cross_dim_head = cross_dim_head,
                attn_dropout = attn_dropout,
                ff_dropout = ff_dropout,
                weight_tie_layers = weight_tie_layers,
                self_per_cross_attn = self_per_cross_attn
            )
            for _ in range(depth)
        ])
        
        # self.translator = nn.Linear(in_features=embed_dim, out_features=encoder_embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        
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

    def get_num_layers(self):
        return len(self.blocks)

    # @torch.jit.ignore
    # def no_weight_decay(self):
    #     return {'pos_embed', 'age_embed', 'gender_embed', 'who_grade_embed', 'group_embed', 'idh_embed', 'mgmt_embed', 'eor_embed', 'kps_embed', 'latents'}
    
        # # set all the parameters in the model to not have weight decay
        # no_decay_params = set()
        # for k, v in self.named_parameters():
        #     no_decay_params.add(k)
        # return no_decay_params

    def forward_features(self, x):
        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        return x

    def forward(
        self,
        data,
        mask = None,
    ):
        age, gender, who_grade, group, idh, mgmt, eor, kps = data['age'], data['gender'], data['who_grade'], data['group'], data['idh'], data['mgmt'], data['eor'], data['kps']
        age_x = self.age_embed(age).unsqueeze(1)
        gender_x = self.gender_embed(gender).unsqueeze(1)
        if self.use_concept:
            who_grade_x = self.who_grade_fc(who_grade)
            group_x = self.group_fc(group)
            idh_x = self.idh_fc(idh)
            # mgmt_x = self.mgmt_fc(mgmt)
        else:
            who_grade_x = self.who_grade_embed(who_grade).unsqueeze(1)
            group_x = self.group_embed(group).unsqueeze(1)
            idh_x = self.idh_embed(idh).unsqueeze(1)
        mgmt_x = self.mgmt_embed(mgmt).unsqueeze(1)
        eor_x = self.eor_embed(eor).unsqueeze(1)
        kps_x = self.kps_embed(kps).unsqueeze(1)
        
        clinical_x = torch.cat([age_x, gender_x, who_grade_x, group_x, idh_x, mgmt_x, eor_x, kps_x], dim=1)
        # clinical_x = torch.cat([who_grade_x, group_x, idh_x, mgmt_x, eor_x, kps_x], dim=1)
        clinical_x = clinical_x + self.pos_embed
        
        b, t, d, device, dtype = *clinical_x.shape, clinical_x.device, clinical_x.dtype
        
        x = repeat(self.latents, 'n d -> b n d', b = b)
        # x = torch.cat((clinical_x, x), dim=1)
        # x = x + self.pos_embed


        # x = self.forward_features(x)

        # return x[:, t:]
        
        
        for i, blk in enumerate(self.blocks):
            x = blk(x, context = clinical_x, mask = mask)

        # x = self.translator(x)
        x = self.norm(x)
        
        return x
    
    def get_last_selfattention( 
        self,
        data,
        mask = None,
    ):
        age, gender, who_grade, group, idh, mgmt, eor, kps = data['age'], data['gender'], data['who_grade'], data['group'], data['idh'], data['mgmt'], data['eor'], data['kps']
        age_x = self.age_embed(age).unsqueeze(1)
        gender_x = self.gender_embed(gender).unsqueeze(1)
        if self.use_concept:
            who_grade_x = self.who_grade_fc(who_grade)
            group_x = self.group_fc(group)
            idh_x = self.idh_fc(idh)
            # mgmt_x = self.mgmt_fc(mgmt)
        else:
            who_grade_x = self.who_grade_embed(who_grade).unsqueeze(1)
            group_x = self.group_embed(group).unsqueeze(1)
            idh_x = self.idh_embed(idh).unsqueeze(1)
        mgmt_x = self.mgmt_embed(mgmt).unsqueeze(1)
        eor_x = self.eor_embed(eor).unsqueeze(1)
        kps_x = self.kps_embed(kps).unsqueeze(1)
        
        clinical_x = torch.cat([age_x, gender_x, who_grade_x, group_x, idh_x, mgmt_x, eor_x, kps_x], dim=1)
        # clinical_x = torch.cat([who_grade_x, group_x, idh_x, mgmt_x, eor_x, kps_x], dim=1)
        clinical_x = clinical_x + self.pos_embed
        
        b, t, d, device, dtype = *clinical_x.shape, clinical_x.device, clinical_x.dtype
        
        x = repeat(self.latents, 'n d -> b n d', b = b)
        for i, blk in enumerate(self.blocks):
            if i < len(self.blocks) - 1:
                x = blk(x, context = x, mask = mask)
            else:
                attn = blk(x, context = clinical_x, mask = mask, return_attn = True)
        return attn