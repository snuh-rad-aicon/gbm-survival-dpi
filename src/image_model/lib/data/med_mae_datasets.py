import random
from json import load
import os
import math
import numpy as np
import pandas as pd

import torch
from monai import data
# from monai.data import load_decathlon_datalist
# from monai.apps import DecathlonDataset, CrossValidation

from packaging import version
_persistent_workers = False if version.parse(torch.__version__) < version.parse('1.8.2') else True

class Sampler(torch.utils.data.Sampler):
    def __init__(self, dataset, num_replicas=None, rank=None,
                 shuffle=True, make_even=True):
        if num_replicas is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            num_replicas = torch.distributed.get_world_size()
        if rank is None:
            if not torch.distributed.is_available():
                raise RuntimeError("Requires distributed package to be available")
            rank = torch.distributed.get_rank()
        self.shuffle = shuffle
        self.make_even = make_even
        self.dataset = dataset
        self.num_replicas = num_replicas
        self.rank = rank
        self.epoch = 0
        self.num_samples = int(math.ceil(len(self.dataset) * 1.0 / self.num_replicas))
        self.total_size = self.num_samples * self.num_replicas
        indices = list(range(len(self.dataset)))
        self.valid_length = len(indices[self.rank:self.total_size:self.num_replicas])

    def __iter__(self):
        if self.shuffle:
            g = torch.Generator()
            g.manual_seed(self.epoch)
            indices = torch.randperm(len(self.dataset), generator=g).tolist()
        else:
            indices = list(range(len(self.dataset)))
        if self.make_even:
            if len(indices) < self.total_size:
                if self.total_size - len(indices) < len(indices):
                    indices += indices[:(self.total_size - len(indices))]
                else:
                    extra_ids = np.random.randint(low=0,high=len(indices), size=self.total_size - len(indices))
                    indices += [indices[ids] for ids in extra_ids]
            assert len(indices) == self.total_size
        indices = indices[self.rank:self.total_size:self.num_replicas]
        self.num_samples = len(indices)
        return iter(indices)

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        self.epoch = epoch


import os
from glob import glob
import numpy as np
import json
import random
import nibabel as nib
# import ants
from tqdm import tqdm
import torch
from torch.utils.data import Dataset
from torch.multiprocessing import Pool


dataroot_server = os.environ.get("GBM_METADATA_ROOT", "")
project_subdir = os.environ.get("GBM_PROJECT_SUBDIR", "project/study_release")


def age_piecewise_linear_encoding(age, piecewise_interval=[0, 45, 55, 65, 75, 100]):
    age_emb = []
    for i in range(len(piecewise_interval) - 1):
        if age < piecewise_interval[i]:
            age_emb.append(0)
        elif age >= piecewise_interval[i+1]:
            age_emb.append(1)
        else:
            age_emb.append((age - piecewise_interval[i]) / (piecewise_interval[i+1] - piecewise_interval[i]))
        
    return age_emb
        

def label_transform(label):
    patient_id, study_date, op_date, gender, age, who_grade, group, gbl, idh, mgmt, eor, kps, duration, event = label
    
    patient_id = str(int(patient_id)).zfill(8)
    study_date = str(int(study_date)).zfill(8)
    op_date = '0000001'
    
    gender = int(gender)
    age = age_piecewise_linear_encoding(float(int(age)))
    who_grade = int(who_grade) - 1
    group = int(group)
    gbl = int(gbl)
    idh = int(idh) + 1
    mgmt = int(mgmt) + 1
    eor = int(eor) + 1
    kps = int(kps) + 1
    duration = float(duration)
    event = bool(event)
    
    return {'patient_id': patient_id, 'study_date': study_date, 'op_date': op_date, 'gender': gender, 'age': age, 'who_grade': who_grade, 'group': group, 'gbl': gbl, 'idh': idh, 'mgmt': mgmt, 'eor': eor, 'kps': kps, 'duration': duration, 'event': event}

def ont_hot_hot2(num):
    if num == -1:
        return [[0, 0], [0, 0]]
    return [
        [[0, 1], [1, 0]],  # 0에 해당
        [[1, 0], [0, 1]],  # 1에 해당
    ][num] if num in [0, 1] else "Invalid input"

def ont_hot_hot3(num):
    if num == -1:
        return [[0, 0], [0, 0], [0, 0]]
    return [
        [[0, 1], [1, 0], [1, 0]],  # 0에 해당
        [[1, 0], [0, 1], [1, 0]],  # 1에 해당
        [[1, 0], [1, 0], [0, 1]]   # 2에 해당
    ][num] if num in [0, 1, 2] else "Invalid input"


def concept_label_transform(label):
    who_grade_label = label['who_grade'] - 1
    group_label = label['group'] - 1
    idh_label = label['idh'] - 1
    mgmt_label = label['mgmt'] - 1
    
    # who_grade_label = ont_hot_hot3(who_grade_label)
    # group_label = ont_hot_hot3(group_label)
    # idh_label = ont_hot_hot2(idh_label)
    # mgmt_label = ont_hot_hot2(mgmt_label)

    return dict(list(label.items()) + list({'who_grade_label': who_grade_label, 'group_label': group_label, 'idh_label': idh_label, 'mgmt_label': mgmt_label}.items()))


class MRIs(Dataset):
    def __init__(self, args, transform, phase):
        super().__init__()
        self.dataroot = args.dataroot
        self.metadata_root = getattr(args, "metadata_root", None) or dataroot_server or self.dataroot
        self.project_subdir = getattr(args, "project_subdir", None) or project_subdir
        self.metadata_root = getattr(args, "metadata_root", None) or dataroot_server or self.dataroot
        self.project_subdir = getattr(args, "project_subdir", None) or project_subdir
        self.transform = transform
        self.phase = phase
        self.mode = args.mode
        self.finetune = True if 'finetune' in args.model_training else False
        self.input_mode = args.input_mode
        self.center = 'SITE_A'

        self.dataset = []
        self.patient_list = []
        self.label_dict = {}
        
        self.append_site_a()
        self.append_site_b()
        
        self.label_dict = {k: v for k, v in self.label_dict.items() if k.split('_')[0] in self.patient_list}
        self.label_dict = {k: concept_label_transform(v) for k, v in self.label_dict.items()}

        self.event_dataset = [data_path for data_path in self.dataset if self.label_dict[f'{data_path[6]}_{data_path[7]}']['event']]
        
        print(f'Total {self.phase} dataset size - patient: {len(list(set([p[6] for p in self.dataset])))}, study: {len(self.patient_list)}, volume: {len(self.dataset)}')
        
    def get_event_data(self):
        # data_path = random.choice(self.event_dataset)
        # t1, t1ce, t2, flair, mask, tumor_mask, patient_id, study_date = self._single_scan(data_path)
        t1, t1ce, t2, flair, mask, tumor_mask, patient_id, study_date = random.choice(self.event_dataset)
        data = self.transform({'t1': t1, 't1ce': t1ce, 't2': t2, 'flair': flair, 'mask': mask, 'tumor_mask': tumor_mask})
        
        label = self.label_dict[f'{patient_id}_{study_date}']
        if self.phase == 'train':
            label['who_grade'] = 0 if random.random() > 0.5 else label['who_grade']
            label['group'] = 0 if random.random() > 0.5 else label['group']
            label['idh'] = 0 if random.random() > 0.5 else label['idh']
            label['mgmt'] = 0 if random.random() > 0.5 else label['mgmt']
            label['eor'] = 0 if random.random() > 0.5 else label['eor']
            label['kps'] = 0 if random.random() > 0.5 else label['kps']
        
        intervention_idx = [label['who_grade'], label['group'], label['idh'], label['mgmt']]
        intervention_idx = [1 if i != 0 else 0 for i in intervention_idx] if self.phase != 'train' and self.finetune else [1, 1, 1, 1]
        label['intervention_idx'] = intervention_idx
        
        label = {k: v if type(v) == str else torch.tensor(v) for k, v in label.items()}
        data.update(label)
        
        return data
        
    def __getitem__(self, index):
        # data_path = self.dataset[index]
        # t1, t1ce, t2, flair, mask, tumor_mask, patient_id, study_date = self._single_scan(data_path)
        t1, t1ce, t2, flair, mask, tumor_mask, patient_id, study_date = self.dataset[index]
        data_path = f'{self.dataroot}/{self.center}/{self.project_subdir}/nifti/{patient_id}/{study_date}'
        data = self.transform({'t1': t1, 't1ce': t1ce, 't2': t2, 'flair': flair, 'mask': mask, 'tumor_mask': tumor_mask, 'patient_id': patient_id, 'study_date': study_date})
        
        label = self.label_dict[f'{patient_id}_{study_date}']
        if self.phase == 'train':
            label['who_grade'] = 0 if random.random() > 0.5 else label['who_grade']
            label['group'] = 0 if random.random() > 0.5 else label['group']
            label['idh'] = 0 if random.random() > 0.5 else label['idh']
            label['mgmt'] = 0 if random.random() > 0.5 else label['mgmt']
            label['eor'] = 0 if random.random() > 0.5 else label['eor']
            label['kps'] = 0 if random.random() > 0.5 else label['kps']
        elif self.phase == 'valid':
            pass
        elif self.phase == 'test':
            if self.input_mode == 'image':
                label['who_grade'] = 0
                label['group'] = 0
                label['idh'] = 0
                label['mgmt'] = 0
                label['eor'] = 0
                label['kps'] = 0
            elif self.input_mode == 'image_cv2':
                label['eor'] = 0
                label['kps'] = 0
            elif self.input_mode == 'image_cv3':
                label['who_grade'] = 0
                label['group'] = 0
                label['idh'] = 0
                label['mgmt'] = 0
                
        intervention_idx = [label['who_grade'], label['group'], label['idh'], label['mgmt']]
        intervention_idx = [1 if i > 0 else 0 for i in intervention_idx]
        label['intervention_idx'] = intervention_idx

        label = {k: v if type(v) == str else torch.tensor(v) for k, v in label.items()}
        data.update(label)
        
        data.update({'patient_dir': data_path})
        
        return data

    def __len__(self):
        """Return the total number of images in the dataset."""
        return len(self.dataset)
        
    def _single_scan(self, patient_dir):
        patient_id, study_date = patient_dir.split('/')[-2], patient_dir.split('/')[-1]
        t1_path = os.path.join(patient_dir, 't1.nii.gz')
        t1ce_path = os.path.join(patient_dir, 't1ce.nii.gz')
        t2_path = os.path.join(patient_dir, 't2.nii.gz')
        flair_path = os.path.join(patient_dir, 'flair.nii.gz')
        mask_path = os.path.join(patient_dir, 'brain_mask.nii.gz')
        tumor_mask_path = os.path.join(patient_dir, 'tumor_mask.nii.gz')
        
        t1 = nib.load(t1_path).get_fdata()
        t1ce = nib.load(t1ce_path).get_fdata()
        t2 = nib.load(t2_path).get_fdata()
        flair = nib.load(flair_path).get_fdata()
        mask = nib.load(mask_path).get_fdata()
        tumor_mask = nib.load(tumor_mask_path).get_fdata()
        
        return [t1, t1ce, t2, flair, mask, tumor_mask, patient_id, study_date]

    def append_site_a(self):
        label_path = os.path.join(self.metadata_root, 'SITE_A', self.project_subdir, 'info', 'label.csv')
        df = pd.read_csv(label_path)

        df = df[['patient_id', 'study_date', 'op_date', 'gender', 'age', 'who_grade', 'group', 'gbl', 'idh', 'mgmt', 'eor', 'kps', 'duration_month', 'event']]
        for i in range(len(df)):
            label = label_transform(df.iloc[i])
            patient_id, study_date = label['patient_id'], label['study_date']
            self.label_dict[f'{patient_id}_{study_date}'] = label

        json_phase = 'train' if self.phase == 'train' else 'test'
        json_path = os.path.join(self.metadata_root, 'SITE_A', self.project_subdir, 'source_code', f'{json_phase}_list.json')
        
        # patient_list = json.load(open(json_path, 'r'))
        patient_list = json.load(open(json_path, 'r'))[:4] if self.phase != 'train' and self.mode == 'pretrain' else json.load(open(json_path, 'r'))
        
        dataset_site_a = glob(os.path.join(self.dataroot, 'SITE_A', self.project_subdir, 'nifti', '*', '*'))
        dataset_site_a = [p for p in dataset_site_a if f'{p.split("/")[-2]}' in patient_list]
        self.dataset += [self._single_scan(p) for p in dataset_site_a]
        # self.dataset += dataset_site_a
        self.patient_list += patient_list
        
        print(f'SITE_A {self.phase} dataset size - subject: {len(list(set([p.split("/")[-2] for p in dataset_site_a])))}, visit: {len(patient_list)}, volume: {len(dataset_site_a)}')
        
    def append_site_b(self):
        label_path = os.path.join(self.metadata_root, 'SITE_B', self.project_subdir, 'info', 'label.csv')
        df = pd.read_csv(label_path)

        df = df[['patient_id', 'study_date', 'op_date', 'gender', 'age', 'who_grade', 'group', 'gbl', 'idh', 'mgmt', 'eor', 'kps', 'duration_month', 'event']]
        for i in range(len(df)):
            label = label_transform(df.iloc[i])
            patient_id, study_date = label['patient_id'], label['study_date']
            self.label_dict[f'{patient_id}_{study_date}'] = label
            
        json_phase = 'train' if self.phase == 'train' else 'test'
        json_path = os.path.join(self.metadata_root, 'SITE_B', self.project_subdir, 'source_code', f'{json_phase}_list.json')
        
        patient_list = json.load(open(json_path, 'r'))
        patient_list = json.load(open(json_path, 'r'))[:4] if self.phase != 'train' and self.mode == 'pretrain' else json.load(open(json_path, 'r'))
        
        dataset_site_b = glob(os.path.join(self.dataroot, 'SITE_B', self.project_subdir, 'nifti', '*', '*'))
        dataset_site_b = [p for p in dataset_site_b if f'{p.split("/")[-2]}' in patient_list]
        self.dataset += [self._single_scan(p) for p in dataset_site_b]
        # self.dataset += dataset_site_b
        self.patient_list += patient_list
        
        print(f'SITE_B {self.phase} dataset size - subject: {len(list(set([p.split("/")[-2] for p in dataset_site_b])))}, visit: {len(patient_list)}, volume: {len(dataset_site_b)}')
        

class MRIsTrain(MRIs):
    def __init__(self, args, transform):
        super().__init__(args, transform=transform, phase='train')


class MRIsValidation(MRIs):
    def __init__(self, args, transform):
        super().__init__(args, transform=transform, phase='valid')
        

# get data loaders
def get_train_loader(args, batch_size, workers, train_transform=None):
    print(f'Train {workers}')
    train_ds = MRIsTrain(args, transform=train_transform)
    train_sampler = Sampler(train_ds) if args.distributed else None
    train_loader = data.DataLoader(train_ds,
                                    batch_size=batch_size,
                                    shuffle=(train_sampler is None),
                                    num_workers=workers,
                                    sampler=train_sampler,
                                    pin_memory=True,
                                    persistent_workers=False,
                                    drop_last=False)
    return train_loader


def get_val_loader(args, batch_size, workers, val_transform=None):
    print(f'Validation {workers}')
    val_ds = MRIsValidation(args, transform=val_transform)
    val_sampler = Sampler(val_ds, shuffle=False) if args.distributed else None
    val_loader = data.DataLoader(val_ds,
                                 batch_size=batch_size,
                                 shuffle=False,
                                 num_workers=workers,
                                 sampler=val_sampler,
                                 pin_memory=True,
                                 persistent_workers=False,
                                 drop_last=False)
    return val_loader


class MRIsTest(MRIs):
    def __init__(self, args, transform, phase='test', load_all=False):
        self.dataroot = args.dataroot
        self.transform = transform
        self.phase = phase
        self.load_all = load_all
        
        self.mode = args.mode
        self.finetune = True if 'finetune' in args.model_training else False
        self.input_mode = args.input_mode
        self.center = args.center

        self.dataset = []
        self.patient_list = []
        self.label_dict = {}
        
        self.append_center(args.center)

        # self.dataset = self.dataset[:10]
        
        self.label_dict = {k: v for k, v in self.label_dict.items() if k.split('_')[0] in self.patient_list}
        self.label_dict = {k: concept_label_transform(v) for k, v in self.label_dict.items()}

        print(f'{args.center} {self.phase} dataset size - patient: {len(list(set([p[6] for p in self.dataset])))}, study: {len(self.patient_list)}, volume: {len(self.dataset)}')
        
    def append_center(self, center):
        if center == 'SITE_A':
            label_path = os.path.join(self.metadata_root, 'SITE_A', self.project_subdir, 'info', 'label.csv')
            json_path = os.path.join(self.metadata_root, 'SITE_A', self.project_subdir, 'source_code', f'{self.phase}_list.json')
            dataset = glob(os.path.join(self.dataroot, 'SITE_A', self.project_subdir, 'nifti', '*', '*'))
        elif center == 'SITE_B':
            label_path = os.path.join(self.metadata_root, 'SITE_B', self.project_subdir, 'info', 'label.csv')
            json_path = os.path.join(self.metadata_root, 'SITE_B', self.project_subdir, 'source_code', f'{self.phase}_list.json')
            dataset = glob(os.path.join(self.dataroot, 'SITE_B', self.project_subdir, 'nifti', '*', '*'))
        elif center == 'SITE_C':
            label_path = os.path.join(self.metadata_root, 'SITE_C', self.project_subdir, 'info', 'label.csv')
            dataset = glob(os.path.join(self.dataroot, 'SITE_C', self.project_subdir, 'nifti', '*', '*'))
        elif center == 'SITE_D':
            label_path = os.path.join(self.metadata_root, 'SITE_D', self.project_subdir, 'info', 'label.csv')
            dataset = glob(os.path.join(self.dataroot, 'SITE_D', self.project_subdir, 'nifti', '*', '*'))
        else:
            assert False
    
        df = pd.read_csv(label_path)
        df = df[['patient_id', 'study_date', 'op_date', 'gender', 'age', 'who_grade', 'group', 'gbl', 'idh', 'mgmt', 'eor', 'kps', 'duration_month', 'event']]
        for i in range(len(df)):
            label = label_transform(df.iloc[i])
            patient_id, study_date = label['patient_id'], label['study_date']
            self.label_dict[f'{str(patient_id).zfill(8)}_{str(study_date).zfill(8)}'] = label
            
        if (center == 'SITE_A' or center == 'SITE_B') and not self.load_all:
            patient_list = json.load(open(json_path, 'r'))
            dataset_center = [p for p in dataset if f'{p.split("/")[-2]}' in patient_list]
            self.dataset += [self._single_scan(p) for p in dataset_center]
            self.patient_list += patient_list
        else:
            dataset_center = dataset
            self.dataset += [self._single_scan(p) for p in dataset_center]
            self.patient_list += [f'{p.split("/")[-2]}' for p in dataset]


def get_infer_train_loader(args, batch_size, workers, test_transform=None, phase='train', load_all=False):
    print(f'Center: {args.center} - {phase} {workers}')
    test_ds = MRIsTest(args, transform=test_transform, phase=phase, load_all=load_all)
    test_loader = data.DataLoader(test_ds,
                                  batch_size=batch_size,
                                  shuffle=False,
                                  num_workers=workers,
                                  pin_memory=False,
                                  persistent_workers=False)
    return test_loader



def get_test_loader(args, batch_size, workers, test_transform=None, phase='test', load_all=False):
    print(f'Center: {args.center} - {phase} {workers}')
    test_ds = MRIsTest(args, transform=test_transform, phase=phase, load_all=load_all)
    test_loader = data.DataLoader(test_ds,
                                  batch_size=batch_size,
                                  shuffle=False,
                                  num_workers=workers,
                                  pin_memory=False,
                                  persistent_workers=False)
    return test_loader
