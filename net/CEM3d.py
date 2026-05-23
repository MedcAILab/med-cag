import torch
import torch.nn as nn
from net.ResNet3d import generate_model_3d

class CEM3d(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = generate_model_3d(model_depth=50, n_classes=6, include_top=False)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.eiln_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.eiln_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.tcw_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.tcw_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.gic_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.gic_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.goc_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.goc_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.cic_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.cic_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.flu_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.flu_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.c_fc = nn.Linear(512*2,1)
        self.y_fc = nn.Linear(512*6,1)

        for m in self.modules():  # 权重初始化
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x, labels=None):
        x = self.backbone(x)
        h = self.avgpool(x)
        h = torch.flatten(h, 1)
        eiln0 = self.eiln_emb0(h)
        eiln1 = self.eiln_emb1(h)
        eiln = self.c_fc(torch.cat((eiln0,eiln1),dim=1))
        tcw0 = self.tcw_emb0(h)
        tcw1 = self.tcw_emb1(h)
        tcw = self.c_fc(torch.cat((tcw0,tcw1),dim=1))
        gic0 = self.gic_emb0(h)
        gic1 = self.gic_emb1(h)
        gic = self.c_fc(torch.cat((gic0, gic1), dim=1))
        goc0 = self.goc_emb0(h)
        goc1 = self.goc_emb1(h)
        goc = self.c_fc(torch.cat((goc0, goc1), dim=1))
        cic0 = self.cic_emb0(h)
        cic1 = self.cic_emb1(h)
        cic = self.c_fc(torch.cat((cic0, cic1), dim=1))
        flu0 = self.flu_emb0(h)
        flu1 = self.flu_emb1(h)
        flu = self.c_fc(torch.cat((flu0, flu1), dim=1))

        if labels is None:
            eiln_p = torch.sigmoid(eiln)
            eiln_emb = eiln_p*eiln1 + (1-eiln_p)*eiln0
            tcw_p = torch.sigmoid(tcw)
            tcw_emb = tcw_p*tcw1 + (1-tcw_p)*tcw0
            gic_p = torch.sigmoid(gic)
            gic_emb = gic_p*gic1 + (1-gic_p)*gic0
            goc_p = torch.sigmoid(goc)
            goc_emb = goc_p*goc1 + (1-goc_p)*goc0
            cic_p = torch.sigmoid(cic)
            cic_emb = cic_p*cic1 + (1-cic_p)*cic0
            flu_p = torch.sigmoid(flu)
            flu_emb = flu_p*flu1 + (1-flu_p)*flu0
        else:
            eiln_p = (labels[:,0]).unsqueeze(1)
            eiln_emb = eiln_p * eiln1 + (1 - eiln_p) * eiln0
            tcw_p = (labels[:,1]).unsqueeze(1)
            tcw_emb = tcw_p * tcw1 + (1 - tcw_p) * tcw0
            gic_p = (labels[:,2]).unsqueeze(1)
            gic_emb = gic_p * gic1 + (1 - gic_p) * gic0
            goc_p = (labels[:,3]).unsqueeze(1)
            goc_emb = goc_p * goc1 + (1 - goc_p) * goc0
            cic_p = (labels[:,4]).unsqueeze(1)
            cic_emb = cic_p * cic1 + (1 - cic_p) * cic0
            flu_p = (labels[:,5]).unsqueeze(1)
            flu_emb = flu_p * flu1 + (1 - flu_p) * flu0

        c_emb = torch.cat((eiln_emb,tcw_emb,gic_emb,goc_emb,cic_emb,flu_emb),dim=1)
        y = self.y_fc(c_emb)

        return torch.cat((eiln,tcw,gic,goc,cic,flu,y),dim=1)

if __name__ == '__main__':
    input = torch.randn([4,3,8,224,224])
    labels = torch.randint(0,2,(4,7))
    model = CEM3d()
    output = model(input,labels)
    print(output.shape)