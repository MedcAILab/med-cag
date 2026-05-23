# 复现 Concept Embedding Models: Beyond the Accuracy-Explainability Trade-Off
import torch
import torch.nn as nn
from net.ResNet2d import generate_model

class CEM2d(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = generate_model(model_depth=50, n_classes=7, include_top=False)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.irs_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.irs_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.ncm_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.ncm_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.hohe_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.hohe_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.pf_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.pf_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.hh_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.hh_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.cla_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.cla_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.st_emb0 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.st_emb1 = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU()
        )
        self.c_fc = nn.Linear(512*2,1)
        self.y_fc = nn.Linear(512*7,1)

        for m in self.modules():  # 权重初始化
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x, labels=None):
        x = self.backbone(x)
        h = self.avgpool(x)
        h = torch.flatten(h, 1)
        irs0 = self.irs_emb0(h)
        irs1 = self.irs_emb1(h)
        irs = self.c_fc(torch.cat((irs0,irs1),dim=1))
        ncm0 = self.ncm_emb0(h)
        ncm1 = self.ncm_emb1(h)
        ncm = self.c_fc(torch.cat((ncm0,ncm1),dim=1))
        hohe0 = self.hohe_emb0(h)
        hohe1 = self.hohe_emb1(h)
        hohe = self.c_fc(torch.cat((hohe0, hohe1), dim=1))
        pf0 = self.pf_emb0(h)
        pf1 = self.pf_emb1(h)
        pf = self.c_fc(torch.cat((pf0, pf1), dim=1))
        hh0 = self.hh_emb0(h)
        hh1 = self.hh_emb1(h)
        hh = self.c_fc(torch.cat((hh0, hh1), dim=1))
        cla0 = self.cla_emb0(h)
        cla1 = self.cla_emb1(h)
        cla = self.c_fc(torch.cat((cla0, cla1), dim=1))
        st0 = self.st_emb0(h)
        st1 = self.st_emb1(h)
        st = self.c_fc(torch.cat((st0, st1), dim=1))

        if labels is None:
            irs_p = torch.sigmoid(irs)
            irs_emb = irs_p*irs1 + (1-irs_p)*irs0
            ncm_p = torch.sigmoid(ncm)
            ncm_emb = ncm_p*ncm1 + (1-ncm_p)*ncm0
            hohe_p = torch.sigmoid(hohe)
            hohe_emb = hohe_p*hohe1 + (1-hohe_p)*hohe0
            pf_p = torch.sigmoid(pf)
            pf_emb = pf_p*pf1 + (1-pf_p)*pf0
            hh_p = torch.sigmoid(hh)
            hh_emb = hh_p*hh1 + (1-hh_p)*hh0
            cla_p = torch.sigmoid(cla)
            cla_emb = cla_p*cla1 + (1-cla_p)*cla0
            st_p = torch.sigmoid(st)
            st_emb = st_p*hh1 + (1-st_p)*st0
        else:
            irs_p = (labels[:,0]).unsqueeze(1)
            irs_emb = irs_p * irs1 + (1 - irs_p) * irs0
            ncm_p = (labels[:,1]).unsqueeze(1)
            ncm_emb = ncm_p * ncm1 + (1 - ncm_p) * ncm0
            hohe_p = (labels[:,2]).unsqueeze(1)
            hohe_emb = hohe_p * hohe1 + (1 - hohe_p) * hohe0
            pf_p = (labels[:,3]).unsqueeze(1)
            pf_emb = pf_p * pf1 + (1 - pf_p) * pf0
            hh_p = (labels[:,4]).unsqueeze(1)
            hh_emb = hh_p * hh1 + (1 - hh_p) * hh0
            cla_p = (labels[:,5]).unsqueeze(1)
            cla_emb = cla_p * cla1 + (1 - cla_p) * cla0
            st_p = (labels[:,6]).unsqueeze(1)
            st_emb = st_p * hh1 + (1 - st_p) * st0

        c_emb = torch.cat((irs_emb,ncm_emb,hohe_emb,pf_emb,hh_emb,cla_emb,st_emb),dim=1)
        y = self.y_fc(c_emb)

        return torch.cat((irs,ncm,hohe,pf,hh,cla,st,y),dim=1)

if __name__ == '__main__':
    input = torch.randn([4,3,512,512])
    labels = torch.randint(0,2,(4,8))
    model = CEM2d()
    output = model(input,labels)
    print(output.shape)