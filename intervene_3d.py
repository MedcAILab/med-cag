import os
import numpy as np
from net import ConceptCLIP_MS
import pandas as pd
import dicaugment as dca
import torch
from dataset_3d import _convert_image_to_rgb, to0_1, normalize
import SimpleITK as sitk

# TODO: 请根据实际环境修改路径
data_dir = './data/Appendix'
model_path = './checkpoints/ConceptAlignE-G/bestauc_bce-cw5.pth'

valid_df = pd.read_csv(os.path.join(data_dir, 'test-concept-label.csv'))
valid_ids = valid_df['ID']

preprocess = dca.Compose([
    dca.Resize(height=224, width=224, depth=8, p=1.0),
    _convert_image_to_rgb,
    to0_1,
    normalize,
])

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print('model_path:', model_path)
model = ConceptCLIP_MS(device=device, class_predict='GCN')
model = model.to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

with torch.no_grad():
    for i, id in enumerate(valid_ids):
        row = valid_df[valid_df.iloc[:, 0] == id]
        id = str(id)
        image = sitk.ReadImage(os.path.join(data_dir, 'image', id + '.nii.gz'))
        image = sitk.GetArrayFromImage(image)
        labels = row.values[0, 1:]
        intervene_label = torch.tensor(labels[:6])
        image = image.transpose(2, 1, 0)
        image = preprocess(image=image)['image']
        image = image.transpose(0, 3, 2, 1)
        image = (torch.tensor(image)).unsqueeze(0)

        logits = model((image.float()).to(device))
        print(id, 'label:', labels[-1])
        print(id, 'before intervene:', (logits[0, -1].sigmoid()).item())

        # 示例：对第 1,2 个概念进行干预
        ic_index = (1, 2)
        logits = model((image.float()).to(device), (intervene_label.float()).to(device), ic_index=ic_index)
        print(id, 'intervene ic:', ic_index)
        print(id, 'after intervene:', (logits[0, -1].sigmoid()).item())
        print('---')
