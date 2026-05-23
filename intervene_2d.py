import os
import numpy as np
from net import ConceptCLIP
import pandas as pd
from torchvision.transforms import Compose, Resize, CenterCrop, Normalize, ToTensor
from torchvision.transforms import InterpolationMode
BICUBIC = InterpolationMode.BICUBIC
from PIL import Image
import torch

def _convert_to_rgb(image):
    return image.convert('RGB')

# TODO: 请根据实际环境修改路径
data_dir = './data/BrEaST'
model_path = './checkpoints/ConceptAlignE-G/bestauc_bce-cw5-f4.pth'

valid_df = pd.read_csv(os.path.join(data_dir, 'test_2025_f4.csv'))
valid_ids = valid_df['ID']

preprocess = Compose([
    Resize(size=224, interpolation=BICUBIC),
    CenterCrop(size=224),
    _convert_to_rgb,
    ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print('model_path:', model_path)
model = ConceptCLIP(device=device, class_predict='GCN')
model = model.to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

with torch.no_grad():
    for i, id in enumerate(valid_ids):
        row = valid_df[valid_df.iloc[:, 0] == id]
        id = str(id)
        image = Image.open(os.path.join(data_dir, 'image', id.zfill(3) + '.png'))
        image = preprocess(image).unsqueeze(0)
        labels = row.values[0, 1:]
        intervene_label = torch.tensor(labels[:7])

        logits = model((image.float()).to(device))
        print(id, 'label:', labels[-1])
        print(id, 'before intervene:', (logits[0, -1].sigmoid()).item())

        # 示例：对第 0,1 个概念进行干预
        ic_index = (0, 1)
        logits = model((image.float()).to(device), (intervene_label.float()).to(device), ic_index=ic_index)
        print(id, 'intervene ic:', ic_index)
        print(id, 'after intervene:', (logits[0, -1].sigmoid()).item())
        print('---')
