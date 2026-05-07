import os
import math
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_auc_score
import numpy as np
from functools import partial

import torch
import torchvision
import torchvision.transforms as transforms
import torch.nn.functional as F

from torchsurv.loss.cox import neg_partial_log_likelihood
from torchsurv.metrics.brier_score import BrierScore
from torchsurv.metrics.cindex import ConcordanceIndex
from torchsurv.metrics.auc import Auc

import sys
sys.path.append('..')
import models
from utils import get_conf, SmoothedValue, concat_all_gather, compute_aucs, LayerDecayValueAssigner
from datasets import ImageListDataset
import data_preprocessing

import wandb

from .base_trainer import BaseTrainer
from lib.data.med_transforms import get_classification_train_transforms, get_val_transforms
from lib.data.med_mae_datasets import get_train_loader, get_val_loader, get_infer_train_loader, get_test_loader

from collections import defaultdict


def accuracy(output, target):
    with torch.no_grad():
        batch_size = target.size(0)
        _, pred = output.topk(1, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        correct_k = correct[:1].view(-1).float().sum(0, keepdim=True)
        print(correct_k)
        res = correct_k.mul_(100.0 / batch_size)
        return res


class CNNTrainer(BaseTrainer):
    r"""
    Vit Trainer
    """
    def __init__(self, args):
        super().__init__(args)
        self.model_name = args.model_name
        self.condition_label = ['age', 'gender', 'who_grade', 'group', 'gbl', 'idh', 'mgmt', 'eor', 'kps']
        self.train_loss_dict = {}
        self.val_loss_dict = {}
        self.val_c_index_dict = {}
        self.val_auc_dict = {}
        self.train_min_loss = 1e5
        self.val_min_loss = 1e5
        self.val_max_c_index = 0
        self.val_max_auc = 0
        self.train_min_loss_post = 1e5
        self.val_min_loss_post = 1e5
        self.val_max_c_index_post = 0
        self.val_max_auc_post = 0
        print(f"==> Model Training: {args.model_training}")

    def init_lr(self):
        args = self.args
        # infer learning rate before changing batch size
        self.lr = args.lr * 20.0

    def build_model(self):
        if self.model_name != 'Unknown' and self.model is None:
            args = self.args
            print(f"=> creating model {self.model_name}")
            
            self.model = getattr(models, self.model_name)(args=args)
            
            # load pretrained weights
            if hasattr(args, 'test') and args.test:
                if args.post_ckpt:
                    args.pretrain = f'{args.ckpt_dir}/best_c_index_post.pth.tar'
                    # args.pretrain = f'{args.ckpt_dir}/best_loss_post.pth.tar'
                else:
                    # args.pretrain = f'{args.ckpt_dir}/best_auc.pth.tar'
                    args.pretrain = f'{args.ckpt_dir}/best_c_index.pth.tar'
                    # args.pretrain = f'{args.ckpt_dir}/best_loss.pth.tar'
                print(f"=> Start loading the model weights from {args.pretrain} for test")
                checkpoint = torch.load(args.pretrain, map_location='cpu')
                state_dict = checkpoint['state_dict']
                msg = self.model.load_state_dict(state_dict, strict=False)
                epoch = checkpoint['epoch']
                print(f'Loading messages: \n {msg}')
                print(f"=> Finish loading pretrained weights from {args.pretrain} epoch {epoch}")
            elif args.pretrain is not None and (args.model_training == 'finetune' or args.model_training == 'finetune2'):
                print(f"=> Start loading pretrained weights from {args.pretrain}")
                checkpoint = torch.load(args.pretrain, map_location='cpu')
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                # import pdb
                # pdb.set_trace()
                for key in list(state_dict.keys()):
                    if key.startswith('encoder.'):
                        state_dict[key[len('encoder.'):]] = state_dict[key]
                        del state_dict[key]
                    # need to concat and load pos embed. too
                    # TODO: unify the learning of pos embed of pretraining and finetuning
                    if key == 'encoder_pos_embed':
                        if self.model.encoder.return_cls_token:
                            pe = torch.zeros([1, 1, state_dict[key].size(-1)])
                            state_dict['pos_embed'] = torch.cat([pe, state_dict[key]], dim=1)
                        else:
                            state_dict['pos_embed'] = state_dict[key]
                        del state_dict[key]
                    if key == 'patch_embed.proj.weight' and \
                        state_dict['patch_embed.proj.weight'].shape != self.model.encoder.patch_embed.proj.weight.shape:
                        del state_dict['patch_embed.proj.weight']
                        del state_dict['patch_embed.proj.bias']
                    if key == 'pos_embed' and \
                        state_dict['pos_embed'].shape != self.model.encoder.pos_embed.shape:
                        del state_dict[key]
                msg = self.model.encoder.load_state_dict(state_dict, strict=False)
                # self.model.load(state_dict)
                # print(f'Loading messages: \n {msg}')
                print(f"=> Finish loading pretrained weights from {args.pretrain}")
                # if there are missing keys, print them
                if len(msg.missing_keys) > 0:
                    print(f"Missing keys: {msg.missing_keys}")
            else:
                print(f"=> No pretrained weights loaded")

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
        # model = self.wrapped_model
        model = self.model
        
        optim_params = model.parameters()
        
        # optim_params = self.get_parameter_groups()
        
        # num_layers = model.get_num_layers()
        # assigner = LayerDecayValueAssigner(args.layer_decay, num_layers)
        # optim_params = self.get_parameter_groups(get_layer_id=assigner.get_layer_id, get_layer_scale=assigner.get_scale)
        
        # TODO: create optimizer factory
        print(args.lr * 100.0)
        self.optimizer = torch.optim.AdamW(optim_params, 
                                            lr=args.lr * 100.0,
                                            betas=(args.beta1, args.beta2),
                                            weight_decay=args.weight_decay)
        
    def build_dataloader(self):
        if self.dataloader is None:
            print("=> creating dataloader")
            args = self.args

            train_transform = get_classification_train_transforms()
            self.dataloader = get_train_loader(args, 
                                                batch_size=self.batch_size,
                                                workers=self.workers,
                                                train_transform=train_transform)
            val_transform = get_val_transforms()
            self.val_dataloader = get_val_loader(args, 
                                                batch_size=self.vis_batch_size,
                                                workers=self.workers,
                                                val_transform=val_transform)

            self.iters_per_epoch = len(self.dataloader)
            self.val_iters_per_epoch = len(self.val_dataloader)
            print(f"==> Length of train dataloader is {self.iters_per_epoch}")
            print(f"==> Length of val dataloader is {self.val_iters_per_epoch}")

            if args.eval_metric == 'c_index':
                self.cox_cindex = ConcordanceIndex()
                self.cox_AUC = Auc()
                self.years_1yr = torch.tensor(12.0)
            else:
                raise NotImplementedError("Only support c_index for now")
        else:
            raise ValueError(f"Dataloader has been created. Do not create twice.")
        print("=> finish creating dataloader")
        
    def build_infer_train_dataloader(self):
        print("=> creating dataloader")
        args = self.args

        test_transform = get_val_transforms()
        self.test_dataloader = get_infer_train_loader(args, 
                                            batch_size=self.vis_batch_size,
                                            workers=self.workers,
                                            test_transform=test_transform)

        self.test_iters_per_epoch = len(self.test_dataloader)
        print(f"==> Length of test dataloader is {self.test_iters_per_epoch}")
        
        if args.eval_metric == 'c_index':
            self.cox_cindex = ConcordanceIndex()
            self.cox_AUC = Auc()
            self.years_1yr = torch.tensor(12.0)
        else:
            raise NotImplementedError("Only support c_index for now")
        
        print("=> finish creating test dataloader")

    def build_test_dataloader(self, phase='test', load_all=False):
        print("=> creating test dataloader")
        args = self.args

        test_transform = get_val_transforms()
        self.test_dataloader = get_test_loader(args, 
                                                batch_size=self.vis_batch_size,
                                                workers=self.workers,
                                                test_transform=test_transform,
                                                phase=phase,
                                                load_all=load_all)

        self.test_iters_per_epoch = len(self.test_dataloader)
        print(f"==> Length of test dataloader is {self.test_iters_per_epoch}")
        
        if args.eval_metric == 'c_index':
            self.cox_cindex = ConcordanceIndex()
            self.cox_AUC = Auc()
            self.years_1yr = torch.tensor(12.0)
        else:
            raise NotImplementedError("Only support c_index for now")
        
        print("=> finish creating test dataloader")

    def run(self):
        args = self.args
        # Compute iterations when resuming
        niters = args.start_epoch * self.iters_per_epoch

        for epoch in range(args.start_epoch, args.epochs):
            if args.distributed:
                self.dataloader.sampler.set_epoch(epoch)
                self.val_dataloader.sampler.set_epoch(epoch)

            # train for one epoch
            niters, loss = self.epoch_train(epoch, niters)

            # evaluate after each epoch training
            if epoch == 0 or (epoch + 1) % args.eval_freq == 0:
                val_meters, val_c_index, val_mAUC = self.evaluate(epoch=epoch, niters=niters)
                
            val_loss = val_meters['loss'].global_avg
            
            self.train_loss_dict[epoch] = loss
            self.val_loss_dict[epoch] = val_loss
            self.val_c_index_dict[epoch] = val_c_index            
            self.val_auc_dict[epoch] = val_mAUC
            
            self.plot_loss()
            self.plot_c_index()
            self.plot_auc()
            
            if not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank == 0):
                if val_loss < self.val_min_loss:
                    self.val_min_loss = val_loss
                    self.save_checkpoint(
                        {
                            'epoch': epoch + 1,
                            'model_name': args.model_name,
                            'state_dict': self.model.state_dict(),
                            'optimizer' : self.optimizer.state_dict(),
                        }, 
                        is_best=True, 
                        filename=f'{args.ckpt_dir}/best_loss.pth.tar'
                    )
                if val_c_index > self.val_max_c_index:
                    self.val_max_c_index = val_c_index
                    self.save_checkpoint(
                        {
                            'epoch': epoch + 1,
                            'model_name': args.model_name,
                            'state_dict': self.model.state_dict(),
                            'optimizer' : self.optimizer.state_dict(),
                        }, 
                        is_best=True, 
                        filename=f'{args.ckpt_dir}/best_c_index.pth.tar'
                    )
                if val_mAUC > self.val_max_auc:
                    self.val_max_auc = val_mAUC
                    self.save_checkpoint(
                        {
                            'epoch': epoch + 1,
                            'model_name': args.model_name,
                            'state_dict': self.model.state_dict(),
                            'optimizer' : self.optimizer.state_dict(),
                        }, 
                        is_best=True, 
                        filename=f'{args.ckpt_dir}/best_auc.pth.tar'
                    )
                if epoch > 40:
                    if val_loss < self.val_min_loss_post:
                        self.val_min_loss_post = val_loss
                        self.save_checkpoint(
                            {
                                'epoch': epoch + 1,
                                'model_name': args.model_name,
                                'state_dict': self.model.state_dict(),
                                'optimizer' : self.optimizer.state_dict(),
                            }, 
                            is_best=True, 
                            filename=f'{args.ckpt_dir}/best_loss_post.pth.tar'
                        )
                    if val_c_index > self.val_max_c_index_post:
                        self.val_max_c_index_post = val_c_index
                        self.save_checkpoint(
                            {
                                'epoch': epoch + 1,
                                'model_name': args.model_name,
                                'state_dict': self.model.state_dict(),
                                'optimizer' : self.optimizer.state_dict(),
                            },
                            is_best=True, 
                            filename=f'{args.ckpt_dir}/best_c_index_post.pth.tar'
                        )
                    if val_mAUC > self.val_max_auc_post:
                        self.val_max_auc_post = val_mAUC
                        self.save_checkpoint(
                            {
                                'epoch': epoch + 1,
                                'model_name': args.model_name,
                                'state_dict': self.model.state_dict(),
                                'optimizer' : self.optimizer.state_dict(),
                            }, 
                            is_best=True, 
                            filename=f'{args.ckpt_dir}/best_auc_post.pth.tar'
                        )

                if epoch == 0 or (epoch + 1) % args.save_freq == 0:
                    self.save_checkpoint(
                        {
                            'epoch': epoch + 1,
                            'model_name': args.model_name,
                            'state_dict': self.model.state_dict(),
                            'optimizer' : self.optimizer.state_dict(),
                        }, 
                        is_best=False, 
                        filename=f'{args.ckpt_dir}/checkpoint_{epoch:04d}.pth.tar'
                    )

            # if epoch > 700:
            #     break

    def epoch_train(self, epoch, niters):
        args = self.args
        train_loader = self.dataloader
        train_dataset = train_loader.dataset
        model = self.wrapped_model
        optimizer = self.optimizer

        # switch to train mode
        model.train()

        pbar = tqdm(enumerate(train_loader), total=len(train_loader), position=0, leave=False)
        for i, batch_data in pbar:
            self.adjust_learning_rate(epoch + i / self.iters_per_epoch, args)
            
            image = batch_data['input']
            event = batch_data['event']
            duration = batch_data['duration']
            
            if event.sum().item() == 0:
                event_data = train_dataset.get_event_data()
                random_idx = torch.randint(0, len(event), (1,))
                
                image[random_idx] = event_data['input']
                event[random_idx] = event_data['event']
                duration[random_idx] = event_data['duration']

            if args.gpu is not None:
                # check if monai meta tendor, convert to tensor
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                event = event.cuda(args.gpu, non_blocking=True)
                duration = duration.cuda(args.gpu, non_blocking=True)

            loss = self.train_class_batch(model, image, condition, event, duration)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # tqdm update description
            if i % args.print_freq == 0:
                if 'lr_scale' in optimizer.param_groups[0]:
                    last_layer_lr = optimizer.param_groups[0]['lr'] / optimizer.param_groups[0]['lr_scale']
                else:
                    last_layer_lr = optimizer.param_groups[0]['lr']

                pbar.set_description(f'Train Epoch {epoch:03d}/{args.epochs} | Iter {i:05d}/{self.iters_per_epoch} | Init Lr {self.lr:.03f} | Lr {last_layer_lr:.03f} | Loss {loss.item():.03f}')
                if args.rank == 0:
                    wandb.log(
                        {
                        "lr": last_layer_lr,
                        "Loss": loss.item(),
                        },
                        step=niters,
                    )
                    
            niters += 1
        return niters, loss.item()

    @staticmethod
    def train_class_batch(model, samples, condition, event, duration):
        log_hz = model(samples, condition)
        loss = neg_partial_log_likelihood(log_hz, event, duration, reduction="mean")
        return loss
    
    @torch.no_grad()
    def evaluate(self, epoch, niters):
        args = self.args
        model = self.wrapped_model
        val_loader = self.val_dataloader
        meters = defaultdict(SmoothedValue)

        # switch to evaluation mode
        model.eval()

        log_hz_list = []
        event_list = []
        time_list = []

        pbar = tqdm(enumerate(val_loader), total=len(val_loader), position=0, leave=False)
        for i, batch_data in pbar:
            image = batch_data['input']
            event = batch_data['event']
            duration = batch_data['duration']

            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)
                
            output = model(image, condition)
            loss = neg_partial_log_likelihood(output, event, duration, reduction="mean")
            
            log_hz_list.append(output)
            event_list.append(event)
            time_list.append(duration)

            batch_size = image.size(0)
            meters['loss'].update(value=loss.item(), n=batch_size)

        if args.distributed:
            for k, v in meters.items():
                v.synchronize_between_processes()
        
        log_hz_list = concat_all_gather(torch.cat(log_hz_list, dim=0), args.distributed).cpu()
        event_list = concat_all_gather(torch.cat(event_list, dim=0), args.distributed).cpu()
        time_list = concat_all_gather(torch.cat(time_list, dim=0), args.distributed).cpu()
        
        c_index = self.cox_cindex(log_hz_list, event_list, time_list).item()
        mAUC = self.cox_AUC(log_hz_list, event_list, time_list, new_time=self.years_1yr).item()

        pbar.set_description(f'Val Epoch {epoch:03d}/{args.epochs} | Loss {meters["loss"].global_avg:.03f} | C-Index {c_index:.03f} | AUC 1yr {mAUC:.03f}')
        if args.rank == 0:
            wandb.log(
                {
                 "Val Loss": meters['loss'].global_avg,
                 "C-Index": c_index,
                 "AUC 1yr": mAUC,
                },
                step=niters,
            )
            
        return meters, c_index, mAUC
    

    @torch.no_grad()
    def test(self):
        args = self.args
        model = self.model
        test_loader = self.test_dataloader

        # switch to evaluation mode
        model.eval()

        log_hz_list = []
        event_list = []
        time_list = []

        result_dict = {}
        metric_dict = {}
        pbar = tqdm(enumerate(test_loader), total=len(test_loader), position=0, leave=False)
        for i, batch_data in pbar:
            image = batch_data['input']
            event = batch_data['event']
            duration = batch_data['duration']
            patient_id, study_date = batch_data['patient_id'], batch_data['study_date']
            
            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)

            output = model(image, condition)
            
            log_hz_list.append(output)
            event_list.append(event)
            time_list.append(duration)
            
            for i, (p_id, s_date, out, ent, dur) in enumerate(zip(patient_id, study_date, output, event, duration)):
                result_dict[f'{p_id}_{s_date}'] = {'output': out.cpu(), 'event': ent.cpu(), 'duration': dur.cpu()}
                
        log_hz_list = concat_all_gather(torch.cat(log_hz_list, dim=0), args.distributed).cpu()
        event_list = concat_all_gather(torch.cat(event_list, dim=0), args.distributed).cpu()
        time_list = concat_all_gather(torch.cat(time_list, dim=0), args.distributed).cpu()
        
        # c_index = self.cox_cindex(log_hz_list, event_list, time_list).item()
        # mAUC = self.cox_AUC(log_hz_list, event_list, time_list, new_time=self.years_1yr).item()
        c_index = 0.0
        mAUC = 0.0

        return result_dict, c_index, mAUC
        
    @torch.no_grad()
    def encode(self):
        args = self.args
        model = self.model
        test_loader = self.test_dataloader

        # switch to evaluation mode
        model.eval()

        result_dict = {}
        pbar = tqdm(enumerate(test_loader), total=len(test_loader), position=0, leave=False)
        for i, batch_data in pbar:
            image = batch_data['input']
            event = batch_data['event']
            duration = batch_data['duration']
            patient_id, study_date = batch_data['patient_id'], batch_data['study_date']

            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)

            output = model.encode(image, condition)
            
            for i, (p_id, s_date, out, ent, dur) in enumerate(zip(patient_id, study_date, output, event, duration)):
                result_dict[f'{p_id}_{s_date}'] = {'output': out.cpu(), 'event': ent.cpu(), 'duration': dur.cpu()}
                
        return result_dict
        
    @torch.no_grad()
    def encode_image(self):
        args = self.args
        model = self.model
        test_loader = self.test_dataloader

        # switch to evaluation mode
        model.eval()

        result_dict = {}
        pbar = tqdm(enumerate(test_loader), total=len(test_loader), position=0, leave=False)
        for i, batch_data in pbar:
            image = batch_data['input']
            event = batch_data['event']
            duration = batch_data['duration']
            patient_id, study_date = batch_data['patient_id'], batch_data['study_date']

            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)

            output = model.encode_image(image, condition)
            
            for i, (p_id, s_date, out, ent, dur) in enumerate(zip(patient_id, study_date, output, event, duration)):
                result_dict[f'{p_id}_{s_date}'] = {'output': out.cpu(), 'event': ent.cpu(), 'duration': dur.cpu()}
                
        return result_dict
        
        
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
        
    def plot_c_index(self):
        args = self.args
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(list(self.val_c_index_dict.keys()), list(self.val_c_index_dict.values()), label='val')
        ax.set_xlabel('Epochs')
        ax.set_ylabel('C-Index')
        ax.set_title(f'{args.model_name} C-Index')
        ax.legend()
        fig.savefig(f'{args.output_dir}/c_index.png')
        plt.close(fig)
        
    def plot_auc(self):
        args = self.args
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(list(self.val_auc_dict.keys()), list(self.val_auc_dict.values()), label='val')
        ax.set_xlabel('Epochs')
        ax.set_ylabel('AUC')
        ax.set_title(f'{args.model_name} AUC')
        ax.legend()
        fig.savefig(f'{args.output_dir}/auc.png')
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


    def adjust_learning_rate(self, epoch, args):
        """Base schedule: CosineDecay with warm-up."""
        init_lr = self.lr
        if epoch < args.warmup_epochs:
            cur_lr = init_lr * epoch / args.warmup_epochs
        else:
            cur_lr = init_lr * 0.5 * (1. + math.cos(math.pi * (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)))
        for param_group in self.optimizer.param_groups:
            if 'lr_scale' in param_group:
                param_group['lr'] = cur_lr * param_group['lr_scale']
            else:
                param_group['lr'] = cur_lr
    
    def adjust_posemb_rate(self, epoch, args):
        """Base schedule: Cosine Increase"""
        pe_rate = 1. - 0.5 * (1. + math.cos(math.pi * epoch / args.epochs))
        return pe_rate