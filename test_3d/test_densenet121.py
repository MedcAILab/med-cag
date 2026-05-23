import os
import numpy as np
import pandas as pd
import dicaugment as dca
import torch
from diy_fuction import metrics
from dataset_3d import _convert_image_to_rgb,to0_1,normalize
import SimpleITK as sitk

from net import DenseNet3d_121

valid_df = pd.read_csv('./data/valid-concept-label.csv')  # TODO: 请根据实际环境修改路径
valid_ids = valid_df['ID']
test_df = pd.read_csv('./data/test-concept-label.csv')  # TODO: 请根据实际环境修改路径
test_ids = test_df['ID']

preprocess = dca.Compose([
                dca.Resize(height=224,width=224,depth=8,p=1.0),
                _convert_image_to_rgb,
                to0_1,
                normalize,
            ])

device = torch.device("cuda:0")
model = DenseNet3d_121
model = model.to(device)
model_path = './checkpoints/DenseNet121/bestauc_bce.pth'  # TODO: 请根据实际环境修改路径
print(model_path)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

pros_dict = {'CLASS':[]}
labels_dict = {'CLASS':[]}
datas_dict = {'ID':[],'CLASS':[],'pCLASS':[]}

with torch.no_grad():
    for i, id in enumerate(valid_ids):
        row = valid_df[valid_df.iloc[:, 0] == id]
        id = str(id)
        image = sitk.ReadImage(os.path.join('./data/image', id + '.nii.gz'))  # TODO: 请根据实际环境修改路径
        image = sitk.GetArrayFromImage(image)
        label = row.values[0,-1]
        image = image.transpose(2, 1, 0)
        image = preprocess(image=image)['image']
        image = image.transpose(0, 3, 2, 1)
        image = (torch.tensor(image)).unsqueeze(0)
        logit = model((image.float()).to(device))[:, 0]
        pros_dict['CLASS'].append((logit[0].sigmoid()).cpu())
        labels_dict['CLASS'].append(label)

        datas_dict['ID'].append(id)
        datas_dict['CLASS'].append(label)
        datas_dict['pCLASS'].append((logit[0].sigmoid()).item())
df = pd.DataFrame(datas_dict)
df.to_csv('./results/DenseNet121/valid_p.csv', index=False, encoding='utf-8-sig')  # TODO: 请根据实际环境修改路径

auc_dict, acc_dict, sen_dict, spe_dict, best_th_dict = metrics(pros_dict, labels_dict)
print("===> valid auc:", auc_dict)
print("===> valid acc:", acc_dict)
print("===> valid sen:", sen_dict)
print("===> valid spe:", spe_dict)
print("===> valid th:", best_th_dict)

pros_dict = {'CLASS':[]}
labels_dict = {'CLASS':[]}
datas_dict = {'ID':[],'CLASS':[],'pCLASS':[]}

with torch.no_grad():
    for i, id in enumerate(test_ids):
        row = test_df[test_df.iloc[:, 0] == id]
        id = str(id)
        image = sitk.ReadImage(os.path.join('./data/image', id + '.nii.gz'))  # TODO: 请根据实际环境修改路径
        image = sitk.GetArrayFromImage(image)
        label = row.values[0,-1]
        image = image.transpose(2, 1, 0)
        image = preprocess(image=image)['image']
        image = image.transpose(0, 3, 2, 1)
        image = (torch.tensor(image)).unsqueeze(0)
        logit = model((image.float()).to(device))[:, 0]
        pros_dict['CLASS'].append((logit[0].sigmoid()).cpu())
        labels_dict['CLASS'].append(label)

        datas_dict['ID'].append(id)
        datas_dict['CLASS'].append(label)
        datas_dict['pCLASS'].append((logit[0].sigmoid()).item())
df = pd.DataFrame(datas_dict)
df.to_csv('./results/DenseNet121/test_p.csv', index=False, encoding='utf-8-sig')  # TODO: 请根据实际环境修改路径

auc_dict, acc_dict, sen_dict, spe_dict, best_th_dict = metrics(pros_dict, labels_dict)
print("===> test auc:", auc_dict)
print("===> test acc:", acc_dict)
print("===> test sen:", sen_dict)
print("===> test spe:", spe_dict)
print("===> test th:", best_th_dict)
