import torch.nn as nn

class CLIPAdapter(nn.Module):
    def __init__(self,dim):
        super().__init__()
        # 特征相加的权重
        self.linearw = nn.Sequential(
            nn.Linear(dim,1),
            nn.Sigmoid(),
        )
        self.linear1 = nn.Sequential(
            nn.Linear(dim,dim//4, bias=False),
            nn.ReLU()
        )
        self.linear2 = nn.Sequential(
            nn.Linear(dim//4,dim, bias=False),
            nn.ReLU()
        )

    def forward(self, x):
        weight = self.linearw(x)
        adapter_embs = self.linear1(x)
        adapter_embs = self.linear2(adapter_embs)
        embs = weight.clamp(0.0,1.0)*adapter_embs + (1-weight.clamp(0.0,1.0))*x
        return embs
