# 复现 Concept Complement Bottleneck Model for Interpretable Medical Image Diagnosis
import os
import torch
import torch.nn as nn
from net.ResNet2d import generate_model
from transformers import AutoTokenizer, AutoModel
import config
import torch.nn.functional as F

class CCBM2d(nn.Module):
    def __init__(self,
                 device,
                 dim=512,
                 num_head=8,
                 num_concept=7,
                 num_class=2):
        super().__init__()
        self.device = device
        self.dim = dim
        self.num_head = num_head
        self.num_concept = num_concept
        self.num_class = num_class
        self.dc = (dim//num_head)**-0.5
        self.image_encoder = generate_model(model_depth=50, include_top=False)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(config.project_path,"ClinicalBERT"))
        self.text_encoder = AutoModel.from_pretrained(os.path.join(config.project_path,"ClinicalBERT"))

        self.q_c = nn.Linear(2048, dim * num_concept, bias=False)
        self.q_u = nn.Linear(2048, dim * num_class, bias=False)

        self.k_c = nn.Linear(768, dim, bias=False)
        self.k_u = nn.Parameter(torch.zeros([num_class,dim]), requires_grad=True)

        self.v_c = nn.Linear(768, dim, bias=False)
        self.v_u = nn.Parameter(torch.zeros([num_class,dim]), requires_grad=True)

        self.fc_irs = nn.Linear(dim, 1)
        self.fc_ncm = nn.Linear(dim, 1)
        self.fc_hohe = nn.Linear(dim, 1)
        self.fc_pf = nn.Linear(dim, 1)
        self.fc_hh = nn.Linear(dim, 1)
        self.fc_cla = nn.Linear(dim, 1)
        self.fc_st = nn.Linear(dim, 1)

        self.fc_u0 = nn.Linear(dim, 1)
        self.fc_u1 = nn.Linear(dim, 1)

        self.fc_y = nn.Linear(num_concept + num_class, 1)

        for m in self.modules():  # 权重初始化
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)

    def forward(self, x, is_train=False):
        B = x.shape[0]
        x = self.image_encoder(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)

        tokens = self.tokenizer(config.BrEaST_Text, padding=True, truncation=True, max_length=256, return_tensors="pt")
        tokens.data['input_ids'] = tokens.data['input_ids'].to(self.device)
        tokens.data['attention_mask'] = tokens.data['attention_mask'].to(self.device)
        text_embs = self.text_encoder(**tokens).last_hidden_state[:, 0, :]

        q_c = (self.q_c(x).reshape(B, self.num_concept, self.num_head, self.dim // self.num_head)).permute(0, 2, 1, 3)
        q_u = (self.q_u(x).reshape(B, self.num_class, self.num_head, self.dim // self.num_head)).permute(0, 2, 1, 3)
        k_c = (self.k_c(text_embs).reshape(1, self.num_concept, self.num_head, self.dim // self.num_head)).permute(0, 2, 1, 3)
        k_u = (self.k_u.reshape(1, self.num_class, self.num_head, self.dim // self.num_head)).permute(0, 2, 1, 3)
        v_c = (self.v_c(text_embs).reshape(1, self.num_concept, self.num_head, self.dim // self.num_head)).permute(0, 2, 1, 3)
        v_u = (self.v_u.reshape(1, self.num_class, self.num_head, self.dim // self.num_head)).permute(0, 2, 1, 3)

        a_c = (((q_c @ k_c.transpose(-2, -1)) * self.dc).softmax(dim=-1) @ v_c).reshape(B, self.num_concept, self.dim)
        a_u = (((q_u @ k_u.transpose(-2, -1)) * self.dc).softmax(dim=-1) @ v_u).reshape(B, self.num_class, self.dim)

        irs = self.fc_irs(a_c[:,0,:])
        ncm = self.fc_ncm(a_c[:,1,:])
        hohe = self.fc_hohe(a_c[:,2,:])
        pf = self.fc_pf(a_c[:,3,:])
        hh = self.fc_hh(a_c[:,4,:])
        cla = self.fc_cla(a_c[:,5,:])
        st = self.fc_st(a_c[:,6,:])

        u0 = self.fc_u0(a_u[:,0,:])
        u1 = self.fc_u1(a_u[:,1,:])

        y = self.fc_y(torch.cat((irs,ncm,hohe,pf,hh,cla,st,u0,u1),dim=1))

        if is_train:
            # 计算相似度
            k_u = k_u.reshape(1,self.num_class, self.dim)
            k_c = k_c.reshape(1,self.num_concept, self.dim)
            cosine_sim_loss = max(0.0,F.cosine_similarity(k_u[:,0,:], k_u[:,1,:])) + max(0.0,F.cosine_similarity(k_u[:,1,:], k_u[:,0,:]))
            for c in range(self.num_concept):
                cosine_sim_loss += max(0.0,F.cosine_similarity(k_u[:,0,:], k_c[:,c,:])) + max(0.0,F.cosine_similarity(k_u[:,1,:], k_c[:,c,:]))
            return torch.cat((irs,ncm,hohe,pf,hh,cla,st,y),dim=1), cosine_sim_loss
        else:
            return torch.cat((irs,ncm,hohe,pf,hh,cla,st,y),dim=1)

if __name__ == '__main__':
    input = torch.randn([4,3,224,224])
    model = CCBM2d(device=torch.device('cpu'))
    output,loss = model(input,is_train=True)
    print(output.shape)