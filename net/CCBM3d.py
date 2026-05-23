# 复现 Concept Complement Bottleneck Model for Interpretable Medical Image Diagnosis
import os
import torch
import torch.nn as nn
from net.ResNet3d import generate_model_3d
from transformers import AutoTokenizer, AutoModel
import config
import torch.nn.functional as F

class CCBM3d(nn.Module):
    def __init__(self,
                 device,
                 dim=512,
                 num_head=8,
                 num_concept=6,
                 num_class=2):
        super().__init__()
        self.device = device
        self.dim = dim
        self.num_head = num_head
        self.num_concept = num_concept
        self.num_class = num_class
        self.dc = (dim//num_head)**-0.5
        self.image_encoder = generate_model_3d(model_depth=50, include_top=False)
        self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(config.project_path,"ClinicalBERT"))
        self.text_encoder = AutoModel.from_pretrained(os.path.join(config.project_path,"ClinicalBERT"))

        self.q_c = nn.Linear(2048, dim * num_concept, bias=False)
        self.q_u = nn.Linear(2048, dim * num_class, bias=False)

        self.k_c = nn.Linear(768, dim, bias=False)
        self.k_u = nn.Parameter(torch.zeros([num_class,dim]), requires_grad=True)

        self.v_c = nn.Linear(768, dim, bias=False)
        self.v_u = nn.Parameter(torch.zeros([num_class,dim]), requires_grad=True)

        self.fc_eiln = nn.Linear(dim, 1)
        self.fc_tcw = nn.Linear(dim, 1)
        self.fc_gic = nn.Linear(dim, 1)
        self.fc_goc = nn.Linear(dim, 1)
        self.fc_cic = nn.Linear(dim, 1)
        self.fc_flu = nn.Linear(dim, 1)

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

        tokens = self.tokenizer(config.Appendix_Text, padding=True, truncation=True, max_length=256, return_tensors="pt")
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

        eiln = self.fc_eiln(a_c[:,0,:])
        tcw = self.fc_tcw(a_c[:,1,:])
        gic = self.fc_gic(a_c[:,2,:])
        goc = self.fc_goc(a_c[:,3,:])
        cic = self.fc_cic(a_c[:,4,:])
        flu = self.fc_flu(a_c[:,5,:])

        u0 = self.fc_u0(a_u[:,0,:])
        u1 = self.fc_u1(a_u[:,1,:])

        y = self.fc_y(torch.cat((eiln,tcw,gic,goc,cic,flu,u0,u1),dim=1))

        if is_train:
            # 计算相似度
            k_u = k_u.reshape(1,self.num_class, self.dim)
            k_c = k_c.reshape(1,self.num_concept, self.dim)
            cosine_sim_loss = max(0.0,F.cosine_similarity(k_u[:,0,:], k_u[:,1,:])) + max(0.0,F.cosine_similarity(k_u[:,1,:], k_u[:,0,:]))
            for c in range(self.num_concept):
                cosine_sim_loss += max(0.0,F.cosine_similarity(k_u[:,0,:], k_c[:,c,:])) + max(0.0,F.cosine_similarity(k_u[:,1,:], k_c[:,c,:]))
            return torch.cat((eiln,tcw,gic,goc,cic,flu,y),dim=1), cosine_sim_loss
        else:
            return torch.cat((eiln,tcw,gic,goc,cic,flu,y),dim=1)

if __name__ == '__main__':
    input = torch.randn([4,3,8,224,224])
    model = CCBM3d(device=torch.device('cpu'))
    output,loss = model(input,is_train=True)
    print(output.shape)