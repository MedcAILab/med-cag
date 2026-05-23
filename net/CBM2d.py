# 复现 Concept Bottleneck Models
import torch
import torch.nn as nn
from net.ResNet2d import generate_model

class CBM2d(nn.Module):
    def __init__(self):
        super().__init__()
        self.conceptnet = generate_model(model_depth=50, n_classes=7)
        self.fc = nn.Linear(7,1)

    def forward(self, x):
        c = self.conceptnet(x)
        y = self.fc(c)
        return torch.cat((c,y),dim=1)

if __name__ == '__main__':
    input = torch.randn([4,3,512,512])
    model = CBM2d()
    output = model(input)
    print(output.shape)