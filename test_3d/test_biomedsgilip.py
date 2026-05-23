import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import numpy as np
from net import ConceptCLIP_MS
import pandas as pd
import dicaugment as dca
import torch
from diy_fuction import metrics
from dataset_3d import _convert_image_to_rgb,to0_1,normalize
import SimpleITK as sitk


valid_df = pd.read_csv('./data/test-concept-label.csv')  # TODO: 请根据实际环境修改路径
valid_ids = valid_df['ID']

preprocess = dca.Compose([
                dca.Resize(height=224,width=224,depth=8,p=1.0),
                _convert_image_to_rgb,
                to0_1,
                normalize,
            ])

device = torch.device("cuda:0")
model_path = './checkpoints/BiomedSgiLIP/bestauc_bce.pth'  # TODO: 请根据实际环境修改路径
print(model_path)
model = ConceptCLIP_MS(device=device, class_predict='FC', use_adapter=False)
model = model.to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

pros_dict = {'EILN':[],'TCW':[],'GIC':[],'GOC':[],'CIC':[],'FLU':[],'CLASS':[]}
labels_dict = {'EILN':[],'TCW':[],'GIC':[],'GOC':[],'CIC':[],'FLU':[],'CLASS':[]}
datas_dict = {'ID':[],
              'EILN':[],'pEILN':[],
              'TCW':[],'pTCW':[],
              'GIC':[],'pGIC':[],
              'GOC':[],'pGOC':[],
              'CIC':[],'pCIC':[],
              'FLU':[],'pFLU':[],
              'CLASS':[],'pCLASS':[]}

with torch.no_grad():
    for i, id in enumerate(valid_ids):
        row = valid_df[valid_df.iloc[:, 0] == id]
        id = str(id)
        image = sitk.ReadImage(os.path.join('./data/image', id + '.nii.gz'))  # TODO: 请根据实际环境修改路径
        image = sitk.GetArrayFromImage(image)
        labels = row.values[0,1:]
        image = image.transpose(2, 1, 0)
        image = preprocess(image=image)['image']
        image = image.transpose(0, 3, 2, 1)
        image = (torch.tensor(image)).unsqueeze(0)
        logits = model((image.float()).to(device))
        datas_dict['ID'].append(id)
        for t, c in enumerate(pros_dict.keys()):
            pros_dict[c].append((logits[0, t].sigmoid()).cpu())
            labels_dict[c].append(labels[t])
            datas_dict[c].append(labels[t])
            datas_dict['p'+c].append((logits[0, t].sigmoid()).item())

df = pd.DataFrame(datas_dict)
# df.to_csv('./results/BiomedSgiLIP/test_p.csv', index=False, encoding='utf-8-sig')  # TODO: 请根据实际环境修改路径

auc_dict, acc_dict, sen_dict, spe_dict, best_th_dict = metrics(pros_dict, labels_dict)
print("===> valid auc:", auc_dict)
print("===> valid acc:", acc_dict)
print("===> valid sen:", sen_dict)
print("===> valid spe:", spe_dict)
print("===> valid th:", best_th_dict)
print("===> valid classify auc:{:.4f},acc:{:.4f},sen:{:.4f},spe:{:.4f}"\
              .format(auc_dict['CLASS'],acc_dict['CLASS'],sen_dict['CLASS'],spe_dict['CLASS']))
concepts_auc = []
concepts_acc = []
concepts_sen = []
concepts_spe = []
for c in auc_dict.keys():
    if c != 'CLASS':
        concepts_auc.append(auc_dict[c])
        concepts_acc.append(acc_dict[c])
        concepts_sen.append(sen_dict[c])
        concepts_spe.append(spe_dict[c])
print("===> valid concept auc:{:.4f},acc:{:.4f},sen:{:.4f},spe:{:.4f}"\
      .format(np.average(concepts_auc), np.average(concepts_acc), np.average(concepts_sen), np.average(concepts_spe)))
