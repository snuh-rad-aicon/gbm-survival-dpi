import os
import time
import random
from pathlib import Path
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

import numpy as np

import torch

import sys
sys.path.append('..')

import lib.models as models
import lib.networks as networks

import wandb

from .base_trainer import BaseTrainer
from lib.data.med_transforms import get_MAE_train_transforms, get_val_transforms
from lib.data.med_mae_datasets import get_train_loader, get_val_loader
from lib.tools.visualization import patches3d_to_grid

from timm.models.layers.helpers import to_3tuple

class MAE3DTrainer(BaseTrainer):
    r"""
    3D Masked Autoencoder Trainer
    """
    def __init__(self, args):
        super().__init__(args)
        # self.model_name = 'MAE3D'
        self.model_name = args.model_name
        self.condition_label = ['age', 'gender', 'who_grade', 'group', 'gbl', 'idh', 'mgmt', 'eor', 'kps']
        self.train_loss_dict = {}
        self.val_loss_dict = {}
        self.train_min_loss = 1e5
        self.val_min_loss = 1e5

    def build_model(self):
        if self.model_name != 'Unknown' and self.model is None:
            args = self.args
            print(f"=> creating model {self.model_name}")

            self.model = getattr(models, self.model_name)(args=args)
            self.wrap_model()
        elif self.model_name == 'Unknown':
            raise ValueError("=> Model name is still unknown")
        else:
            raise ValueError("=> Model has been created. Do not create twice")
        
    def build_optimizer(self):
        assert(self.model is not None and self.wrapped_model is not None), \
                "Model is not created and wrapped yet. Please create model first."
        print("=> creating optimizer")
        args = self.args

        optim_params = self.get_parameter_groups()
        # TODO: create optimizer factory
        self.optimizer = torch.optim.AdamW(optim_params, 
                                            lr=args.lr,
                                            betas=(args.beta1, args.beta2),
                                            weight_decay=args.weight_decay)

    def build_dataloader(self):
        if self.dataloader is None:
            print("=> creating dataloader")
            args = self.args

            train_transform = get_MAE_train_transforms()
            self.dataloader = get_train_loader(args, 
                                                batch_size=self.batch_size,
                                                workers=self.workers,
                                                train_transform=train_transform)
            val_transform = get_val_transforms()
            self.val_dataloader = get_val_loader(args, 
                                                batch_size=args.vis_batch_size,
                                                workers=0,
                                                # workers=self.workers,
                                                val_transform=val_transform)

            self.iters_per_epoch = len(self.dataloader)
            self.val_iters_per_epoch = len(self.val_dataloader)
            print(f"==> Length of train dataloader is {self.iters_per_epoch}")
            print(f"==> Length of val dataloader is {self.val_iters_per_epoch}")
        else:
            raise ValueError(f"Dataloader has been created. Do not create twice.")
        print("=> finish creating dataloader")
    
    def run(self):
        args = self.args
        # Compute iterations when resuming
        niters = args.start_epoch * self.iters_per_epoch

        for epoch in range(args.start_epoch, args.epochs):
            if args.distributed:
                self.dataloader.sampler.set_epoch(epoch)
                self.val_dataloader.sampler.set_epoch(epoch)
                torch.distributed.barrier()
            
            niters, loss = self.epoch_train(epoch, niters)
            _, val_loss = self.epoch_val(epoch, niters)
            
            self.train_loss_dict[epoch] = loss
            self.val_loss_dict[epoch] = val_loss
            
            self.plot_loss()
            
            if loss < self.train_min_loss:
                self.train_min_loss = loss
                
            if not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank == 0):
                if val_loss < self.val_min_loss:
                    print(f"=> best model is saved at epoch {epoch + 1} with val loss {self.val_min_loss:.03f} -> {val_loss:.03f}")
                    self.val_min_loss = val_loss
                    self.save_checkpoint({
                        'epoch': epoch + 1,
                        'model_name': args.model_name,
                        'state_dict': self.model.state_dict(),
                        'optimizer' : self.optimizer.state_dict(),
                    }, is_best=True, filename=f'{args.ckpt_dir}/best_checkpoint_{epoch:04d}.pth.tar')

            if not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank == 0):
                if epoch == 0 or (epoch + 1) % args.save_freq == 0:
                    print(f"=> start saving checkpoint after epoch {epoch + 1}")
                    self.save_checkpoint({
                        'epoch': epoch + 1,
                        'model_name': args.model_name,
                        'state_dict': self.model.state_dict(),
                        'optimizer' : self.optimizer.state_dict(),
                    }, is_best=False, filename=f'{args.ckpt_dir}/checkpoint_{epoch:04d}.pth.tar')

    def epoch_train(self, epoch, niters):
        args = self.args
        train_loader = self.dataloader
        model = self.wrapped_model
        optimizer = self.optimizer

        # switch to train mode
        model.train()
        
        load_start_time = time.time()
        # using tqdm
        pbar = tqdm(enumerate(train_loader), total=len(train_loader), position=0, leave=False)
        for i, batch_data in pbar:
            load_time = time.time() - load_start_time
            # adjust learning at the beginning of each iteration
            self.adjust_learning_rate(epoch + i / self.iters_per_epoch, args)

            # For SSL pretraining, only image data is required for training
            image = batch_data['input']
            mask = batch_data['mask']

            if args.gpu is not None:
                image = image.cuda(args.gpu, non_blocking=True)
                mask = mask.cuda(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}

            # compute output and loss
            forward_start_time = time.time()
            loss = model(image, mask, return_image=False)
            forward_time = time.time() - forward_start_time

            # compute gradient and do SGD step
            bp_start_time = time.time()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()            
            bp_time = time.time() - bp_start_time
            
            # tqdm update description
            if i % args.print_freq == 0:
                pbar.set_description(f'Train Epoch {epoch:03d}/{args.epochs} | Iter {i:05d}/{self.iters_per_epoch} | Init Lr {self.lr:.05f} | Lr {optimizer.param_groups[0]["lr"]:.05f} | Load Time {load_time:.03f}s | Loss {loss.item():.03f}')
                if args.rank == 0:
                    wandb.log(
                        {
                        "lr": optimizer.param_groups[0]['lr'],
                        "Loss": loss.item(),
                        },
                        step=niters,
                    )

            niters += 1
            load_start_time = time.time()
        return niters, loss.item()
    
    def epoch_val(self, epoch, niters):
        args = self.args
        val_loader = self.val_dataloader
        model = self.wrapped_model
        optimizer = self.optimizer

        # switch to evaluate mode
        model.eval()
        
        load_start_time = time.time()
        # using tqdm
        pbar = tqdm(enumerate(val_loader), total=len(val_loader), position=0, leave=False)
        for i, batch_data in pbar:
            load_time = time.time() - load_start_time
            # For SSL pretraining, only image data is required for training
            image = batch_data['input']
            mask = batch_data['mask']

            if args.gpu is not None:
                image = image.cuda(args.gpu, non_blocking=True)
                mask = mask.cuda(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}

            # compute output and loss
            forward_start_time = time.time()
            loss = model(image, mask, return_image=False)
            forward_time = time.time() - forward_start_time

            # tqdm update description
            if i % args.print_freq == 0:
                pbar.set_description(f'Val Epoch {epoch:03d}/{args.epochs} | Iter {i:05d}/{self.val_iters_per_epoch} | Loss {loss.item():.03f}')
                if args.rank == 0:
                    wandb.log(
                        {
                        "Val Loss": loss.item(),
                        },
                        step=niters,
                    )

            niters += 1
            load_start_time = time.time()
        return niters, loss.item()
    
    
    def plot_loss(self):
        args = self.args
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(list(self.train_loss_dict.keys()), list(self.train_loss_dict.values()), label='train')
        ax.plot(list(self.val_loss_dict.keys()), list(self.val_loss_dict.values()), label='val')
        ax.set_xlabel('Epochs')
        ax.set_ylabel('Loss')
        ax.set_title(f'{args.model_name} Loss')
        ax.legend()
        fig.savefig(f'{args.output_dir}/loss.png')
        plt.close(fig)


    def resume(self):
        args = self.args
        if os.path.isfile(args.resume):
            print("=> loading checkpoint '{}'".format(args.resume))
            if args.gpu is None:
                checkpoint = torch.load(args.resume)
            else:
                # Map model to be loaded to specified single gpu.
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.resume, map_location=loc)
            args.start_epoch = checkpoint['epoch']
            self.model.load_state_dict(checkpoint['state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
            print("=> loaded checkpoint '{}' (epoch {})"
                  .format(args.resume, checkpoint['epoch']))
        else:
            print("=> no checkpoint found at '{}'".format(args.resume))