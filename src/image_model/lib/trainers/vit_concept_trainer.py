import os
import math
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import roc_auc_score
import numpy as np
from functools import partial
import nibabel as nib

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

from lib.pytorch_grad_cam_3d import GradCAM, GradCAMPlusPlus, EigenCAM, EigenGradCAM, AblationCAM
from lib.pytorch_grad_cam_3d.utils.model_targets import ExponentialTarget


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


class ViTConceptTrainer(BaseTrainer):
    r"""
    Vit Trainer
    """
    def __init__(self, args):
        super().__init__(args)
        self.model_name = args.model_name
        self.condition_label = ['age', 'gender', 'who_grade', 'group', 'gbl', 'idh', 'mgmt', 'eor', 'kps']
        self.concept_label = ['age', 'gender', 'who_grade', 'group', 'gbl', 'idh', 'mgmt', 'who_grade_label', 'group_label', 'idh_label', 'mgmt_label', 'eor', 'kps']
        self.intervention_order = ['who_grade', 'group', 'idh', 'mgmt']
        self.train_loss_dict = {}
        self.train_concept_loss_dict = {}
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

    def build_model(self):
        if self.model_name != 'Unknown' and self.model is None:
            args = self.args
            print(f"=> creating model {self.model_name}")

            self.concept_loss_fn = torch.nn.BCELoss()
            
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
                print(f'Loading messages: \n {msg}')
                print(f"=> Finish loading pretrained weights from {args.pretrain}")
            elif args.pretrain is not None and args.model_training == 'finetune':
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
            elif args.pretrain is not None and args.model_training == 'finetune2':
                print(f"=> Start loading pretrained weights from {args.pretrain}")
                checkpoint = torch.load(args.pretrain, map_location='cpu')
                if 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
                    
                for key in list(state_dict.keys()):
                    if key.startswith('encoder.'):
                        state_dict[key[len('encoder.'):]] = state_dict[key]
                        del state_dict[key]
                    else:
                        del state_dict[key]
                    # need to concat and load pos embed. too
                    # TODO: unify the learning of pos embed of pretraining and finetuning
                    if key == 'encoder.pos_embed':
                        state_dict['pos_embed'] = state_dict['pos_embed']
                    if key == 'encoder.cls_token':
                        if not self.model.encoder.return_cls_token:
                            del state_dict['cls_token']
                
                msg = self.model.encoder.load_state_dict(state_dict, strict=False)
                
                # # freeze
                # for name, param in self.model.encoder.named_parameters():
                #     param.requires_grad = False
                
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
        
        # optim_params = model.parameters()
        
        # optim_params = self.get_parameter_groups()
        
        num_layers = model.get_num_layers()
        assigner = LayerDecayValueAssigner(args.layer_decay, num_layers)
        optim_params = self.get_parameter_groups(get_layer_id=assigner.get_layer_id, get_layer_scale=assigner.get_scale)

        # TODO: create optimizer factory
        self.optimizer = torch.optim.AdamW(optim_params, 
                                            lr=args.lr,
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
            niters, loss, concept_loss = self.epoch_train(epoch, niters)

            # evaluate after each epoch training
            if epoch == 0 or (epoch + 1) % args.eval_freq == 0:
                val_meters, val_c_index, val_mAUC = self.evaluate(epoch=epoch, niters=niters)
                
            val_loss = val_meters['loss'].global_avg
            
            self.train_loss_dict[epoch] = loss
            self.train_concept_loss_dict[epoch] = concept_loss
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
            intervention_idx = batch_data['intervention_idx']
            
            if event.sum().item() == 0:
                event_data = train_dataset.get_event_data()
                random_idx = torch.randint(0, len(event), (1,))
                
                image[random_idx] = event_data['input']
                event[random_idx] = event_data['event']
                duration[random_idx] = event_data['duration']
                intervention_idx[random_idx] = event_data['intervention_idx']

            if args.gpu is not None:
                # check if monai meta tendor, convert to tensor
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                concept = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.concept_label}
                # intervention_idx = intervention_idx.to(args.gpu, non_blocking=True)
                intervention_idx = None
                event = event.cuda(args.gpu, non_blocking=True)
                duration = duration.cuda(args.gpu, non_blocking=True)

            loss, concept_loss = self.train_class_batch(model, image, concept, intervention_idx, event, duration)

            optimizer.zero_grad()
            (loss + concept_loss).backward()
            optimizer.step()
            
            # tqdm update description
            if i % args.print_freq == 0:
                if 'lr_scale' in optimizer.param_groups[0]:
                    last_layer_lr = optimizer.param_groups[0]['lr'] / optimizer.param_groups[0]['lr_scale']
                else:
                    last_layer_lr = optimizer.param_groups[0]['lr']
                    
                pbar.set_description(f'Train Epoch {epoch:03d}/{args.epochs} | Iter {i:05d}/{self.iters_per_epoch} | Init Lr {self.lr:.03f} | Lr {last_layer_lr:.03f} | Loss {loss.item():.03f} | Concept Loss {concept_loss.item():.03f}')
                if args.rank == 0:
                    wandb.log(
                        {
                        "lr": last_layer_lr,
                        "Loss": loss.item(),
                        "Concept Loss": concept_loss.item(),
                        },
                        step=niters,
                    )
                    
            niters += 1
        return niters, loss.item(), concept_loss.item()

    @staticmethod
    def train_class_batch(model, samples, concept, intervention_idx, event, duration):
        log_hz, concept_preds = model(samples, concept, intervention_idx, train=True)
        loss = neg_partial_log_likelihood(log_hz, event, duration, reduction="mean")
        concept_loss = 0.0
        for idx, concept_name in enumerate(['who_grade_label', 'group_label', 'idh_label']):
            # print(concept_preds[idx].shape, concept[concept_name].shape)
            # concept_label = torch.argmax(concept[concept_name], dim=-1)

            # concept_label = concept_label.float().detach()
            # concept_loss += F.binary_cross_entropy(concept_preds[idx], concept_label, reduction='mean') * 0.1
            
            # concept_label = torch.argmax(concept_label, dim=-1)
            concept_loss += F.cross_entropy(concept_preds[idx], concept[concept_name], reduction='mean')
        return loss, concept_loss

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
            intervention_idx = batch_data['intervention_idx']
            event = batch_data['event']
            duration = batch_data['duration']

            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                concept = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.concept_label}
                intervention_idx = intervention_idx.to(args.gpu, non_blocking=True)
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)
                
            output, concept_preds = model(image, concept, intervention_idx)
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
            # intervention_c = batch_data['intervention_c']
            intervention_idx = batch_data['intervention_idx']
            event = batch_data['event']
            duration = batch_data['duration']
            patient_id, study_date = batch_data['patient_id'], batch_data['study_date']

            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                concept = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.concept_label}
                # intervention_c = intervention_c.to(args.gpu, non_blocking=True)
                intervention_idx = intervention_idx.to(args.gpu, non_blocking=True)
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)

            output, concept_preds = model(image, concept, intervention_idx)
            
            log_hz_list.append(output)
            event_list.append(event)
            time_list.append(duration)
            
            for i, (p_id, s_date, out, ent, dur) in enumerate(zip(patient_id, study_date, output, event, duration)):
                result_dict[f'{p_id}_{s_date}'] = {'output': out.cpu(), 'event': ent.cpu(), 'duration': dur.cpu()}
                
        log_hz_list = concat_all_gather(torch.cat(log_hz_list, dim=0), args.distributed).cpu()
        event_list = concat_all_gather(torch.cat(event_list, dim=0), args.distributed).cpu()
        time_list = concat_all_gather(torch.cat(time_list, dim=0), args.distributed).cpu()
        
        c_index = self.cox_cindex(log_hz_list, event_list, time_list).item()
        mAUC = self.cox_AUC(log_hz_list, event_list, time_list, new_time=self.years_1yr).item()

        return result_dict, c_index, mAUC
        

    @torch.no_grad()
    def concept(self):
        args = self.args
        model = self.model
        test_loader = self.test_dataloader

        # switch to evaluation mode
        model.eval()

        result_dict = {}
        pbar = tqdm(enumerate(test_loader), total=len(test_loader), position=0, leave=False)
        for i, batch_data in pbar:
            image = batch_data['input']
            intervention_idx = batch_data['intervention_idx']
            event = batch_data['event']
            duration = batch_data['duration']
            patient_id, study_date = batch_data['patient_id'], batch_data['study_date']
            
            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                concept = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.concept_label}
                intervention_idx = intervention_idx.to(args.gpu, non_blocking=True)
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)
                
            output, concept_preds = model(image, concept, intervention_idx)
            
            who_grade_trues, group_trues, idh_trues = concept['who_grade_label'], concept['group_label'], concept['idh_label']
            # who_grade_trues = torch.argmax(torch.argmax(who_grade_trues, dim=-1), dim=-1)
            # group_trues = torch.argmax(torch.argmax(group_trues, dim=-1), dim=-1)
            # idh_trues = torch.argmax(torch.argmax(idh_trues, dim=-1), dim=-1)
            who_grade_preds, group_preds, idh_preds = concept_preds
            
            for i, (p_id, s_date, who_grade_true, group_true, idh_true, who_grade_pred, group_pred, idh_pred) in enumerate(zip(patient_id, study_date, who_grade_trues, group_trues, idh_trues, who_grade_preds, group_preds, idh_preds)):
                result_dict[f'{p_id}_{s_date}'] = {'who_grade_true': who_grade_true.cpu(), 'group_true': group_true.cpu(), 'idh_true': idh_true.cpu(), 'who_grade_pred': who_grade_pred.cpu(), 'group_pred': group_pred.cpu(), 'idh_pred': idh_pred.cpu()}
            
            # for i, (p_id, s_date, concept_pred) in enumerate(zip(patient_id, study_date, concept_preds)):
            #     result_dict[f'{p_id}_{s_date}'] = {'concept_pred': concept_pred.cpu()}

        return result_dict
        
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
            intervention_idx = batch_data['intervention_idx']
            event = batch_data['event']
            duration = batch_data['duration']
            patient_id, study_date = batch_data['patient_id'], batch_data['study_date']

            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                concept = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.concept_label}
                intervention_idx = intervention_idx.to(args.gpu, non_blocking=True)
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)
            
            output, concept_preds = model.encode(image, concept, intervention_idx)
            
            for i, (p_id, s_date, out, ent, dur) in enumerate(zip(patient_id, study_date, output, event, duration)):
                result_dict[f'{p_id}_{s_date}'] = {'output': out.cpu(), 'event': ent.cpu(), 'duration': dur.cpu()}
                
        return result_dict
        
    @torch.no_grad()
    def attn(self, save_dir, attn_type='image'):
        args = self.args
        model = self.model
        test_loader = self.test_dataloader
        
        input_size = model.input_size
        patch_size = model.patch_size
        patch_gird = (input_size[0] // patch_size[0], input_size[1] // patch_size[1], input_size[2] // patch_size[2])
        use_cuda = True if args.gpu is not None else False

        # switch to evaluation mode
        model.eval()
        os.makedirs(f'{save_dir}/figures', exist_ok=True)
        os.makedirs(f'{save_dir}/niftis', exist_ok=True)
        
        result_dict = {}
        pbar = tqdm(enumerate(test_loader), total=len(test_loader), position=0, leave=False)
        for i, batch_data in pbar:
            image = batch_data['input']
            intervention_idx = batch_data['intervention_idx']
            event = batch_data['event']
            duration = batch_data['duration']
            patient_id, study_date = batch_data['patient_id'], batch_data['study_date']
            tumor_mask = batch_data['tumor_mask']
            patient_dirs = batch_data['patient_dir']

            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                concept = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.concept_label}
                intervention_idx = intervention_idx.to(args.gpu, non_blocking=True)
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)
            
            if attn_type == 'image':
                attn_batch = model.get_image_selfattention(image, concept, intervention_idx).detach().cpu()
                
                b, nh, q, k = attn_batch.size()
                attn = []
                for attn_layer in attn_batch:
                    reshaped_attn = attn_layer.reshape(attn_layer.size(0), -1).transpose(0, 1) # (nh, q, k) -> (q * k, nh)
                    reshaped_attn = reshaped_attn - reshaped_attn.mean(axis=0)
                    U, S, VT = torch.linalg.svd(reshaped_attn, full_matrices=False)
                    VT_ = VT[0, :]
                    projection = reshaped_attn @ VT_
                    reshaped_attn = projection.reshape(attn_layer.shape[1:])
                    
                    reshaped_attn = reshaped_attn - reshaped_attn.mean(axis=0)
                    U, S, VT = torch.linalg.svd(reshaped_attn, full_matrices=False)
                    VT_ = VT[0, :]
                    projection = reshaped_attn @ VT_
                    
                    attn.append(projection)
                attn = torch.stack(attn, dim=0)
                attn = attn.reshape(-1, patch_gird[0], patch_gird[1], patch_gird[2])
                attn = F.interpolate(attn.unsqueeze(1), size=(input_size[0], input_size[1], input_size[2]), mode='trilinear', align_corners=False)[:, 0].numpy()
                attn = attn - np.min(attn, axis=(1, 2, 3), keepdims=True)
                attn = attn / (1e-9 + np.max(attn, axis=(1, 2, 3), keepdims=True))
            elif attn_type == 'mm':
                attn_batch = model.get_mm_selfattention(image, concept, intervention_idx).detach().cpu()
                attn_batch = attn_batch[:, :, 1:, 1:]
                
                b, nh, q, k = attn_batch.size()
                attn = []
                for attn_layer in attn_batch:
                    reshaped_attn = attn_layer.reshape(attn_layer.size(0), -1).transpose(0, 1) # (nh, q, k) -> (q * k, nh)
                    reshaped_attn = reshaped_attn - reshaped_attn.mean(axis=0)
                    U, S, VT = torch.linalg.svd(reshaped_attn, full_matrices=False)
                    VT_ = VT[0, :]
                    projection = reshaped_attn @ VT_
                    reshaped_attn = projection.reshape(attn_layer.shape[1:])
                    
                    reshaped_attn = reshaped_attn - reshaped_attn.mean(axis=0)
                    U, S, VT = torch.linalg.svd(reshaped_attn, full_matrices=False)
                    VT_ = VT[0, :]
                    projection = reshaped_attn @ VT_
                    
                    attn.append(projection)
                attn = torch.stack(attn, dim=0).numpy()
                attn = attn - np.min(attn, axis=(1), keepdims=True)
                attn = attn / (1e-9 + np.max(attn, axis=(1), keepdims=True))
            elif attn_type == 'table':
                attn_batch = model.get_table_selfattention(image, concept, intervention_idx).detach().cpu()

                print(attn_batch.shape)                
                b, q, k = attn_batch.size()
                attn = []
                for attn_layer in attn_batch:
                    reshaped_attn = attn_layer.transpose(1, 0) # (q, k) -> (k, q)
                    reshaped_attn = reshaped_attn - reshaped_attn.mean(axis=0)
                    U, S, VT = torch.linalg.svd(reshaped_attn, full_matrices=False)
                    VT_ = VT[0, :]
                    projection = reshaped_attn @ VT_
                    projection = projection.reshape(attn_layer.shape[1:])
                    
                    attn.append(projection)
                    
                attn = torch.stack(attn, dim=0).numpy()
                attn = attn - np.min(attn, axis=(1), keepdims=True)
                attn = attn / (1e-9 + np.max(attn, axis=(1), keepdims=True))
                
            for i, (p_id, s_date, p_dir, img, out, mask) in enumerate(zip(patient_id, study_date, patient_dirs, image, attn, tumor_mask)):
                if attn_type == 'image':
                    self.plot_cam(img, out, mask, f'{save_dir}/figures/{p_id}_{s_date}_CAM.png')
                    
                    tumor_mask_path = os.path.join(p_dir, 'tumor_mask.nii.gz')
                    tumor_mask_nifti = nib.load(tumor_mask_path)
                    affine, header = tumor_mask_nifti.affine, tumor_mask_nifti.header
                    CAM_nifti = nib.Nifti1Image(out, affine, header)
                    nib.save(CAM_nifti, f'{save_dir}/niftis/{p_id}_{s_date}.nii.gz')
                elif attn_type == 'mm':
                    self.plot_cam_mm(out, f'{save_dir}/figures/{p_id}_{s_date}_CAM.png')
                    
                    # save as numpy
                    np.save(f'{save_dir}/niftis/{p_id}_{s_date}.npy', out)
                elif attn_type == 'table':
                    self.plot_cam_table(out, f'{save_dir}/figures/{p_id}_{s_date}_CAM.png')
                    
                    # save as numpy
                    np.save(f'{save_dir}/niftis/{p_id}_{s_date}.npy', out)
        
    def cam(self, save_dir, cam_type='image'):
        args = self.args
        model = self.model
        test_loader = self.test_dataloader
        
        input_size = model.input_size
        patch_size = model.patch_size
        patch_gird = (input_size[0] // patch_size[0], input_size[1] // patch_size[1], input_size[2] // patch_size[2])
        use_cuda = True if args.gpu is not None else False

        # switch to evaluation mode
        model.eval()
        os.makedirs(f'{save_dir}/figures', exist_ok=True)
        os.makedirs(f'{save_dir}/niftis', exist_ok=True)

        if cam_type == 'image':
            target_layers = [model.encoder.blocks[-1].norm1]
            reshape_transform = partial(self.reshape_transform, height=patch_gird[0], width=patch_gird[1], depth=patch_gird[2])
            # target_layers = [model.encoder.blocks[-1].norm2]
            # target_layers = [model.encoder.norm]
            # target_layers = [model.encoder.blocks[-1].norm2, model.encoder.norm]
        elif cam_type == 'mm':
            target_layers = [model.mm_encoder.blocks[-1].norm1]
            reshape_transform = partial(self.reshape_transform_mm)
        elif cam_type == 'table':
            target_layers = [model.concept_decoder.blocks[-1].norm1]
            reshape_transform = partial(self.reshape_transform_table)
        
        
        CAM_mode = self.args.CAM_mode
        if CAM_mode == 'GradCAM':
            cam = GradCAM(model=model,
                          target_layers=target_layers,
                          reshape_transform=reshape_transform)
        elif CAM_mode == 'GradCAMPlusPlus':
            cam = GradCAMPlusPlus(model=model,
                                  target_layers=target_layers,
                                  reshape_transform=reshape_transform)
        elif CAM_mode == 'EigenCAM':
            cam = EigenCAM(model=model,
                           target_layers=target_layers,
                           reshape_transform=reshape_transform)
        elif CAM_mode == 'EigenGradCAM':
            cam = EigenGradCAM(model=model,
                               target_layers=target_layers,
                               reshape_transform=reshape_transform)
        elif CAM_mode == 'AblationCAM':
            cam = AblationCAM(model=model,
                              target_layers=target_layers,
                              reshape_transform=reshape_transform)
            
        pbar = tqdm(enumerate(test_loader), total=len(test_loader), position=0, leave=False)
        for i, batch_data in pbar:
            image = batch_data['input']
            event = batch_data['event']
            intervention_idx = batch_data['intervention_idx']
            duration = batch_data['duration']
            patient_id, study_date = batch_data['patient_id'], batch_data['study_date']
            tumor_mask = batch_data['tumor_mask']
            patient_dirs = batch_data['patient_dir']

            if args.gpu is not None:
                image = image.as_tensor().to(args.gpu, non_blocking=True)
                condition = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.condition_label}
                concept = {k: v.to(args.gpu, non_blocking=True) for k, v in batch_data.items() if k in self.concept_label}
                intervention_idx = intervention_idx.to(args.gpu, non_blocking=True)
                event = event.to(args.gpu, non_blocking=True)
                duration = duration.to(args.gpu, non_blocking=True)
                
            targets = [ExponentialTarget()]
            
            output = cam(input_tensor=image,
                         condition_tensor=concept,
                         intervention_tensor=intervention_idx,
                         targets=targets,
                         eigen_smooth=True)
            
            for i, (p_id, s_date, p_dir, img, out, mask) in enumerate(zip(patient_id, study_date, patient_dirs, image, output, tumor_mask)):
                if cam_type == 'image':
                    self.plot_cam(img, out, mask, f'{save_dir}/figures/{p_id}_{s_date}_CAM.png')
                    
                    tumor_mask_path = os.path.join(p_dir, 'tumor_mask.nii.gz')
                    tumor_mask_nifti = nib.load(tumor_mask_path)
                    affine, header = tumor_mask_nifti.affine, tumor_mask_nifti.header
                    CAM_nifti = nib.Nifti1Image(out, affine, header)
                    nib.save(CAM_nifti, f'{save_dir}/niftis/{p_id}_{s_date}.nii.gz')
                elif cam_type == 'mm':
                    self.plot_cam_mm(out, f'{save_dir}/figures/{p_id}_{s_date}_CAM.png')
                    
                    # save as numpy
                    np.save(f'{save_dir}/niftis/{p_id}_{s_date}.npy', out)
                elif cam_type == 'table':
                    self.plot_cam_table(out, f'{save_dir}/figures/{p_id}_{s_date}_CAM.png')
                    
                    # save as numpy
                    np.save(f'{save_dir}/niftis/{p_id}_{s_date}.npy', out)
        
    def reshape_transform(self, tensor, height=14, width=14, depth=14):
        odd = tensor.size(1) % 2
        if odd:
            result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, depth, tensor.size(2))
        else:
            result = tensor[:, :, :].reshape(tensor.size(0), height, width, depth, tensor.size(2))

        result = result.permute(0, 4, 1, 2, 3)
        return result
        
    def reshape_transform_mm(self, tensor):
        odd = tensor.size(1) % 2
        if odd:
            result = tensor[:, 1:, :]

        result = result.permute(0, 2, 1)
        return result
        
    def reshape_transform_table(self, tensor):
        print(tensor.shape)
        odd = tensor.size(1) % 2
        if odd:
            result = tensor[:, 1:, :]

        result = result.permute(0, 2, 1)
        return result
    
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
        
    def plot_concept_loss(self):
        args = self.args
        fig, ax = plt.subplots(1, 1, figsize=(10, 5))
        ax.plot(list(self.train_concept_loss_dict.keys()), list(self.train_concept_loss_dict.values()), label='train')
        ax.set_xlabel('Epochs')
        ax.set_ylabel('Concept Loss')
        ax.set_title(f'{args.model_name} Concept Loss')
        ax.legend()
        fig.savefig(f'{args.output_dir}/concept_loss.png')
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
        
    def plot_cam(self, img, cam, mask, save_path):
        argmax_zaxis_mask = mask.sum(dim=(1, 2)).argmax()
        img = img[0, :, :, argmax_zaxis_mask].cpu().numpy()
        cam = cam[:, :, argmax_zaxis_mask]
        
        fig, ax = plt.subplots(1, 3, figsize=(15, 5))
        ax[0].imshow(img, cmap='gray')
        ax[0].axis('off')
        ax[0].set_title('Image')
        ax[1].imshow(cam, cmap='jet')
        ax[1].axis('off')
        ax[1].set_title('CAM')
        # overlay
        ax[2].imshow(img, cmap='gray')
        ax[2].imshow(cam, cmap='jet', alpha=0.5)
        ax[2].axis('off')
        ax[2].set_title('Overlay')
        
        # add colorbar
        fig.colorbar(ax[1].imshow(cam, cmap='jet'), ax=ax[2], orientation='vertical')
        
        fig.savefig(save_path)
        plt.close(fig)
        
    def plot_cam_mm(self, cam, save_path):
        cam_x = np.arange(0, len(cam))
        plt.plot(cam_x, cam)
        # write 0 - 256 is image feature and 256 - 384 is concept feature to x-axis
        plt.xticks(np.arange(0, len(cam), step=256), ['Image', 'Concept'])
        plt.xlabel('Feature Index')
        plt.ylabel('CAM')
        plt.title('CAM')
        
        # save
        plt.savefig(save_path)
        plt.close()
        
    def plot_cam_table(self, cam, save_path):
        cam_x = np.arange(0, len(cam))
        plt.plot(cam_x, cam)
        # clinical_x = torch.cat([age_x, gender_x, who_grade_x, group_x, idh_x, mgmt_x, eor_x, kps_x], dim=1)
        # write 0 is age, 1 is gender, 2 - 4 is who grade, 5 - 7 is group, 8 - 9 is idh, 10 is mgmt, 11 is eor, 12 is kps
        x_ticks = {0: 'Age', 1: 'gender', 2: 'WHO Grade', 5: 'Group', 8: 'IDH', 10: 'MGMT', 11: 'EOR', 12: 'KPS'}
        plt.xticks(np.array(list(x_ticks.keys())), list(x_ticks.values()))
        # plt.xticks(np.arange(0, len(clinical_x), step=1), ['
        plt.xlabel('Feature Index')
        plt.ylabel('CAM')
        plt.title('CAM')
        
        # save
        plt.savefig(save_path)
        plt.close()
        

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