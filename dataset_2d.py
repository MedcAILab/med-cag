import torch
from torch.utils.data import Dataset
import os
import pandas as pd
from torchvision.transforms import Compose, Resize, CenterCrop, Normalize, RandomResizedCrop, ToTensor
from torchvision.transforms import InterpolationMode
BICUBIC = InterpolationMode.BICUBIC
from PIL import Image

def _convert_to_rgb(image):
    return image.convert('RGB')

class Dataset(torch.utils.data.Dataset):
    def __init__(self, root, label_path, is_train=False):
        super(Dataset, self).__init__()
        self.root = root
        self.path_list = []
        self.labels_list = []
        df = pd.read_csv(label_path)
        self.id_list = df['ID'].tolist()
        for id in self.id_list:
            path = os.path.join(self.root,str(id).zfill(3)+'.png')
            self.path_list.append(path)
            row = df[df.iloc[:, 0] == id]
            labels = row.values[0,1:9].tolist()
            self.labels_list.append(labels)
        if is_train:
            self.preprocess = Compose([
                Resize(size=224, interpolation=BICUBIC), # 按最短边变换到224
                RandomResizedCrop(size=(224, 224), scale=(0.9, 1.0), ratio=(0.75, 1.3333), interpolation=BICUBIC),
                _convert_to_rgb,
                ToTensor(), # 包含对0-255进行归一化
                Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ])
        else:
            self.preprocess = Compose([
                Resize(size=224, interpolation=BICUBIC),
                CenterCrop(size=224),
                _convert_to_rgb,
                ToTensor(),
                Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
            ])

    def __len__(self):
        self.len = len(self.path_list)
        return self.len

    def __getitem__(self, idx):
        image_path = self.path_list[idx]
        image = Image.open(image_path)
        labels = self.labels_list[idx]
        labels = torch.tensor(labels)
        id = self.id_list[idx]
        # 数据预处理
        image = self.preprocess(image)
        sample = {'image': image,'labels': labels, 'id': id}
        return sample



