import torch
from torch.utils.data import Dataset
import os
import numpy as np
import SimpleITK as sitk
import pandas as pd
import dicaugment as dca

def _convert_image_to_rgb(image):
    return {'image':np.stack([image]*3,axis=0)}

def to0_1(image):
    return {'image':image/225.0}

def normalize(image):
    image[0] = (image[0] - 0.48145466) / 0.26862954
    image[1] = (image[1] - 0.4578275) / 0.26130258
    image[2] = (image[2] - 0.40821073) / 0.27577711
    return {'image':image}

class Dataset(torch.utils.data.Dataset):
    def __init__(self, root, label_path, is_train=False):
        super(Dataset, self).__init__()
        self.root = root
        self.path_list = []
        self.labels_list = []
        df = pd.read_csv(label_path)
        self.id_list = df['ID'].tolist()
        for id in self.id_list:
            path = os.path.join(self.root, str(id) + '.nii.gz')
            self.path_list.append(path)
            row = df[df.iloc[:, 0] == id]
            labels = row.values[0, 1:8].tolist()
            self.labels_list.append(labels)
        if is_train:
            self.preprocess = dca.Compose([
                dca.RandomSizedCrop(min_max_height=(90,96),height=224,width=224,depth=8,w2h_ratio=1.0,d2h_ratio=0.09,p=1.0),
                # dca.RandomSizedCrop(min_max_height=(90, 96), height=96, width=96, depth=64, w2h_ratio=1.0,d2h_ratio=0.09, p=1.0),
                _convert_image_to_rgb,
                to0_1,
                normalize,
            ])
        else:
            self.preprocess = dca.Compose([
                dca.Resize(height=224,width=224,depth=8,p=1.0),
                # dca.Resize(height=96, width=96, depth=64, p=1.0),
                _convert_image_to_rgb,
                to0_1,
                normalize,
            ])

    def __len__(self):  # 数据数目
        self.len = len(self.path_list)
        return self.len

    def __getitem__(self, idx):
        image_path = self.path_list[idx]
        image = sitk.ReadImage(image_path)
        image = sitk.GetArrayFromImage(image)
        labels = self.labels_list[idx]
        labels = torch.tensor(labels)
        id = self.id_list[idx]
        # 数据预处理
        image = image.transpose(2,1,0)
        image = self.preprocess(image=image)['image']
        image = image.transpose(0,3,2,1)
        image = torch.tensor(image)
        sample = {'image': image.float(),'labels': labels, 'id': id}
        return sample
