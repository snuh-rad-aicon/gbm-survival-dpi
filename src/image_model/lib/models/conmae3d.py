from matplotlib.pyplot import grid
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

import numpy as np

from timm.models.layers.helpers import to_3tuple
from lib import networks
from lib.networks import patch_embed_layers
from lib.networks.patch_embed_layers import \
    patchify_image, \
    batched_shuffle_indices, \
    PatchEmbed3D, \
    build_3d_sincos_position_embedding, \
    build_perceptron_position_embedding
    

# patchify_image, batched_shuffle_indices, PatchEmbed3D, build_3d_sincos_position_embedding, build_perceptron_position_embedding

__all__ = ["ConMAE3D"]


class ConMAE3D(nn.Module):
    """ Vision Transformer with support for patch or hybrid CNN input stage
    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        input_size = to_3tuple(args.input_size)
        patch_size = to_3tuple(args.patch_size)
        self.input_size = input_size
        self.patch_size = patch_size

        out_chans = args.in_chans * np.prod(self.patch_size)
        self.out_chans = out_chans

        grid_size = []
        for in_size, pa_size in zip(input_size, patch_size):
            assert in_size % pa_size == 0, "input size and patch size are not proper"
            grid_size.append(in_size // pa_size)
        self.grid_size = grid_size

        # build positional encoding for encoder and decoder
        if args.pos_embed_type == 'sincos':
            with torch.no_grad():
                self.encoder_pos_embed = build_3d_sincos_position_embedding(grid_size, 
                                                                            args.encoder_embed_dim, 
                                                                            num_tokens=0)
                self.decoder_pos_embed = build_3d_sincos_position_embedding(grid_size, 
                                                                            args.decoder_embed_dim, 
                                                                            num_tokens=0)
        elif args.pos_embed_type == 'perceptron':
            self.encoder_pos_embed = build_perceptron_position_embedding(grid_size,
                                                                        args.encoder_embed_dim,
                                                                        num_tokens=0)
            with torch.no_grad():
                self.decoder_pos_embed = build_3d_sincos_position_embedding(grid_size, 
                                                                            args.decoder_embed_dim, 
                                                                            num_tokens=0)

        # build encoder and decoder        
        encoder = getattr(networks, 'MAEViTEncoder')
        decoder = getattr(networks, 'MAEViTDecoder')
        
        embed_layer = getattr(patch_embed_layers, args.patchembed)        
        
        self.encoder = encoder(img_size=input_size,
                               patch_size=patch_size,
                               in_chans=args.in_chans,
                               embed_dim=args.encoder_embed_dim,
                               depth=args.encoder_depth,
                               num_heads=args.encoder_num_heads,
                               embed_layer=embed_layer)
        self.decoder = decoder(patch_size=patch_size,
                               num_classes=out_chans,
                               embed_dim=args.decoder_embed_dim,
                               depth=args.decoder_depth,
                               num_heads=args.decoder_num_heads)

        self.encoder_to_decoder = nn.Linear(args.encoder_embed_dim, args.decoder_embed_dim, bias=True)

        self.mask_token = nn.Parameter(torch.zeros(1, 1, args.decoder_embed_dim))
        
        self.patch_norm = nn.LayerNorm(normalized_shape=(out_chans,), eps=1e-6, elementwise_affine=False)

        self.criterion = nn.MSELoss(reduction='none')

        # initialize encoder_to_decoder and mask token
        nn.init.xavier_uniform_(self.encoder_to_decoder.weight)
        nn.init.normal_(self.mask_token, std=.02)

    def forward(self, x, condition=None, return_image=False):
        args = self.args
        batch_size = x.size(0)
        in_chans = x.size(1)
        assert in_chans == args.in_chans
        out_chans = self.out_chans
        x = patchify_image(x, self.patch_size) # [B,gh*gw*gd,ph*pw*pd*C]
        if condition is not None:
            condition = patchify_image(condition, self.patch_size)
            condition = torch.any(condition, dim=-1).detach()

        # compute length for selected and masked
        length = np.prod(self.grid_size)
        sel_length = int(length * (1 - args.mask_ratio))
        msk_length = length - sel_length
        
        # batchwise divide by 1 or -1 by ratio where mask is 1
        mask_condition = None
        if condition is not None:
            mask_condition = condition == 0
            mask_condition = mask_condition.float()
            brain_condition = condition.float()
            for bs in range(batch_size):
                non_zero = brain_condition[bs].nonzero()
                minus_indices = torch.randperm(non_zero.size(0))[:int(args.mask_ratio * non_zero.size(0))]
                for minus_index in minus_indices:
                    mask_condition[bs][non_zero[minus_index]] = 2.0

        # generate batched shuffle indices
        shuffle_indices = batched_shuffle_indices(batch_size, length, device=x.device, condition=mask_condition)
        unshuffle_indices = shuffle_indices.argsort(dim=1)

        # select and mask the input patches
        shuffled_x = x.gather(dim=1, index=shuffle_indices[:, :, None].expand(-1, -1, out_chans))
        sel_x = shuffled_x[:, :sel_length, :]
        msk_x = shuffled_x[:, -msk_length:, :]
        # select and mask the indices
        # shuffle_indices = F.pad(shuffle_indices + 1, pad=(1, 0), mode='constant', value=0)
        sel_indices = shuffle_indices[:, :sel_length]
        # msk_indices = shuffle_indices[:, -msk_length:]

        if condition is not None:
            shuffled_condition = condition.gather(dim=1, index=shuffle_indices)
            sel_condition = shuffled_condition[:, :sel_length]
            msk_condition = shuffled_condition[:, -msk_length:]
            msk_condition = msk_condition[:, :, None].expand(-1, -1, out_chans)
            # msk_condition = msk_condition.unsqueeze(-1).expand(-1, -1, self.out_chans) == 1
        else:
            shuffled_condition = None
            sel_condition = None
            msk_condition = None
        sel_encoder_pos_embed = self.encoder_pos_embed.expand(batch_size, -1, -1).gather(dim=1, index=sel_indices[:, :, None].expand(-1, -1, args.encoder_embed_dim))

        # forward encoder & proj to decoder dimension
        sel_x = self.encoder(sel_x, sel_encoder_pos_embed, condition=sel_condition)
        sel_x = self.encoder_to_decoder(sel_x)

        # combine the selected tokens and mask tokens in the shuffled order
        all_x = torch.cat([sel_x, self.mask_token.expand(batch_size, msk_length, -1)], dim=1)
        # shuffle all the decoder positional encoding
        shuffled_decoder_pos_embed = self.decoder_pos_embed.expand(batch_size, -1, -1).gather(dim=1, index=shuffle_indices[:, :, None].expand(-1, -1, args.decoder_embed_dim))
        # add the shuffled positional embedings to encoder output tokens
        # all_x[:, 1:, :] += shuffled_decoder_pos_embed
        all_x = all_x + shuffled_decoder_pos_embed

        # forward decoder
        all_x = self.decoder(all_x, condition=shuffled_condition)

        # loss
        if condition is not None:
            loss = self.criterion(input=all_x[:, -msk_length:, :], target=self.patch_norm(msk_x.detach()))
            loss = loss * msk_condition
            loss = loss.sum() / msk_condition.sum()
        else:
            loss = self.criterion(input=all_x[:, -msk_length:, :], target=self.patch_norm(msk_x.detach()))
            loss = loss.mean()
        
        if return_image:
            # unshuffled all the tokens
            masked_x = torch.cat([shuffled_x[:, :sel_length, :], 0. * torch.ones(batch_size, msk_length, out_chans).to(x.device)], dim=1).gather(dim=1, index=unshuffle_indices[:, :, None].expand(-1, -1, out_chans))
            recon = all_x[:, 1:, :].gather(dim=1, index=unshuffle_indices[:, :, None].expand(-1, -1, out_chans))
            recon = recon * (x.var(dim=-1, unbiased=True, keepdim=True).sqrt() + 1e-6) + x.mean(dim=-1, keepdim=True)
            return loss, x.detach(), recon.detach(), masked_x.detach()
        else:
            return loss
