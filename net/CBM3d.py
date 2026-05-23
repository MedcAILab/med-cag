import torch
import torch.nn as nn
from net.ResNet3d import generate_model_3d

class CBM3d(nn.Module):
    def __init__(self):
        super().__init__()
        self.conceptnet = generate_model_3d(model_depth=50, n_classes=6)
        self.fc = nn.Linear(6,1)

    def forward(self, x):
        c = self.conceptnet(x)
        y = self.fc(c)
        return torch.cat((c,y),dim=1)

if __name__ == '__main__':
    input = torch.randn([4,3,512,512])
    model = CBM3d()
    output = model(input)
    print(output.shape)