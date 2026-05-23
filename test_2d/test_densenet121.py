import os
import numpy as np
from net import DenseNet2d_121
import pandas as pd
from torchvision.transforms import Compose, Resize, CenterCrop, Normalize, ToTensor
from torchvision.transforms import InterpolationMode
BICUBIC = InterpolationMode.BICUBIC
from PIL import Image
import torch
from diy_fuction import metrics

def _convert_to_rgb(image):
    return image.convert('RGB')

# TODO: 请根据实际环境修改路径
model_path = './checkpoints/DenseNet121/bestauc_bce-f0.pth'
print(model_path)
# TODO: 请根据实际环境修改路径
df = pd.read_csv('./data/test_2025_f0.csv')
ids =df['ID']

preprocess = Compose([
    Resize(size=224, interpolation=BICUBIC),
    CenterCrop(size=224),
    _convert_to_rgb,
    ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])

device = torch.device("cuda:0")
model = DenseNet2d_121
model = model.to(device)
model.load_state_dict(torch.load(model_path,map_location=device))
model.eval()

pros_dict = {'CLASS':[]}
labels_dict = {'CLASS':[]}
datas_dict = {'ID':[],'CLASS':[],'pCLASS':[]}

with torch.no_grad():
    for i,id in enumerate(ids):
        row = df[df.iloc[:, 0] == id]
        id = str(id)
        # TODO: 请根据实际环境修改路径
        image = Image.open(os.path.join('./data/image', id.zfill(3) + '.png'))
        label = row.values[0, -1]
        image = preprocess(image).unsqueeze(0)
        logit = model(image.to(device))[:, 0]
        pros_dict['CLASS'].append((logit[0].sigmoid()).cpu())
        labels_dict['CLASS'].append(label)

        datas_dict['ID'].append(id)
        datas_dict['CLASS'].append(label)
        datas_dict['pCLASS'].append((logit[0].sigmoid()).item())
df = pd.DataFrame(datas_dict)
# TODO: 请根据实际环境修改路径
df.to_csv('./results/DenseNet121/test_p-f0.csv', index=False, encoding='utf-8-sig')

auc_dict, acc_dict, sen_dict, spe_dict, best_th_dict = metrics(pros_dict, labels_dict)
print("===> valid_auc:", auc_dict)
print("===> valid_acc:", acc_dict)
print("===> valid_sen:", sen_dict)
print("===> valid_spe:", spe_dict)
print("===> valid_th_dict:", best_th_dict)
