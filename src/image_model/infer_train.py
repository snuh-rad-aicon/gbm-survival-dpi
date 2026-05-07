import os
import glob
import warnings
warnings.filterwarnings('ignore', category=UserWarning, message='TypedStorage is deprecated')
import json
import pickle

import torch
import torch.multiprocessing as mp
torch.multiprocessing.set_sharing_strategy('file_system')
import wandb

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / 'lib'))

from lib.utils import set_seed, dist_setup, get_conf
import lib.trainers as trainers


def main():
    args = get_conf(True)

    # set seed if required
    set_seed(args.seed)

    main_worker(args.gpu, args)


def main_worker(gpu, args):
    args.gpu = gpu
    ngpus_per_node = args.ngpus_per_node
    # dist_setup(ngpus_per_node, args)

    args.post_ckpt = False
    if os.path.exists(f'./results/{args.input_mode}/{args.center}_train/{args.run_name}'):
        files = glob.glob(f'./results/{args.input_mode}/{args.center}_train/{args.run_name}*')
        for f in files:
            os.remove(f)
        # return
    
    if args.mode == 'finetune':
        if args.model_name in ["ViT3D", "MMViT3D", "SelfMMViT3D", "OTMMViT3D", "CrossMMViT3D", "CondMMEViT3D"]:
            args.trainer_name = f'ViTTrainer'
        elif args.model_name in ["CNN3D"]:
            args.trainer_name = f'CNNTrainer'
        elif args.model_name in ["MMImgViT3D"]:
            args.trainer_name = f'ImgViTTrainer'
        elif args.model_name in ["CnptMMViT3D", "CnptMMEViT3D", "CnptMMGViT3D", "CondCnptMMEViT3D"]:
            args.trainer_name = f'ViTConceptTrainer'
        else:
            raise ValueError(f"Model name {args.model_name} is not defined")
        
    # init trainer
    trainer_class = getattr(trainers, f'{args.trainer_name}', None)
    assert trainer_class is not None, f"Trainer class {args.trainer_name} is not defined"
    trainer = trainer_class(args)
    
    # create model
    trainer.build_model()
    trainer.model = trainer.model.to(args.gpu)
    
    trainer.build_infer_train_dataloader()
    
    results, c_index, mAUC = trainer.test()

    for key in results:
        for k in results[key]:
            results[key][k] = results[key][k].numpy()
    
    os.makedirs(f'./results/{args.input_mode}/{args.center}_train', exist_ok=True)
    with open(f'./results/{args.input_mode}/{args.center}_train/{args.run_name}', 'wb') as f:
        pickle.dump(results, f)
    
    # save the c-index and mAUC
    with open(f'./results/{args.input_mode}/{args.center}_train/{args.run_name}_c_index.txt', 'w') as f:
        f.write(str(c_index))
    with open(f'./results/{args.input_mode}/{args.center}_train/{args.run_name}_mAUC.txt', 'w') as f:
        f.write(str(mAUC))


if __name__ == '__main__':
    main()
