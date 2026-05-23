import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2'
import numpy as np
from net import ConceptCLIP
import pandas as pd
from torchvision.transforms import Compose, Resize, CenterCrop, Normalize, ToTensor
from torchvision.transforms import InterpolationMode
BICUBIC = InterpolationMode.BICUBIC
from PIL import Image
import torch
from diy_fuction import metrics

def _convert_to_rgb(image):
    return image.convert('RGB')

f = '5'
# TODO: 请根据实际环境修改路径
df = pd.read_csv(f'./data/new_test_1147_f{f}.csv')
ids =df['ID']

preprocess = Compose([
    Resize(size=224, interpolation=BICUBIC),
    CenterCrop(size=224),
    _convert_to_rgb,
    ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])

device=torch.device("cuda:0")
# TODO: 请根据实际环境修改路径
model_path = f'./checkpoints/ConceptAlignE-G/New1_split_bestauc_bce-f{f}.pth'
model = ConceptCLIP(device=device,class_predict='GCN')
model = model.to(device)
model.load_state_dict(torch.load(model_path,map_location=device))
model.eval()
print(model_path)

pros_dict = {'IRS':[],'NCM':[],'HoHE':[],'PF':[],'HH':[],'CAL':[],'ST':[],'CLASS':[]}
labels_dict = {'IRS':[],'NCM':[],'HoHE':[],'PF':[],'HH':[],'CAL':[],'ST':[],'CLASS':[]}
datas_dict = {'ID':[],
              'IRS':[],'pIRS':[],
              'NCM':[],'pNCM':[],
              'HoHE':[],'pHoHE':[],
              'PF':[],'pPF':[],
              'HH':[],'pHH':[],
              'CAL':[],'pCAL':[],
              'ST':[],'pST':[],
              'CLASS':[],'pCLASS':[]}

with torch.no_grad():
    for i,id in enumerate(ids):
        row = df[df.iloc[:, 0] == id]
        id = str(id)
        # TODO: 请根据实际环境修改路径
        image = Image.open(os.path.join('./data/image', id.zfill(3) + '.png'))
        labels = row.values[0,1:]
        image = preprocess(image).unsqueeze(0)
        logits = model(image.to(device))
        datas_dict['ID'].append(id)
        for t, c in enumerate(pros_dict.keys()):
            pros_dict[c].append((logits[0, t].sigmoid()).cpu())
            labels_dict[c].append(labels[t])
            datas_dict[c].append(labels[t])
            datas_dict['p' + c].append((logits[0, t].sigmoid()).item())

df = pd.DataFrame(datas_dict)
# TODO: 请根据实际环境修改路径
# df.to_csv('./results/ConceptAlignE-G/test_p-f{}.csv'.format(f), index=False, encoding='utf-8-sig')

auc_dict, acc_dict, sen_dict, spe_dict, best_th_dict = metrics(pros_dict, labels_dict)
print("===> auc:", auc_dict)
print("===> acc:", acc_dict)
print("===> sen:", sen_dict)
print("===> spe:", spe_dict)
print("===> th_dict:", best_th_dict)
print("===> classify auc:{:.4f},acc:{:.4f},sen:{:.4f},spe:{:.4f}"\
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
print("===> concept auc:{:.4f},acc:{:.4f},sen:{:.4f},spe:{:.4f}"\
      .format(np.average(concepts_auc), np.average(concepts_acc), np.average(concepts_sen), np.average(concepts_spe)))
