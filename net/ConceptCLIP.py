import torch
from torch import nn
from net.CLIPAdapter import CLIPAdapter
from config import project_path,BrEaST_Concept
from open_clip import create_model_and_transforms, get_tokenizer
from open_clip.factory import _MODEL_CONFIGS
import json
from torch_geometric.utils import dense_to_sparse
from torch_geometric.nn import GCNConv
import torch.nn.functional as F

class GCN(nn.Module):
    def __init__(self, dim, n_class):
        super().__init__()
        self.conv1 = GCNConv(dim,dim//4)
        self.fc = nn.Linear(dim//4,n_class)

    def forward(self, x, logit):
        adj_matrix = torch.zeros([x.shape[0],x.shape[0]])
        # 由图像流向概念
        # adj_matrix[0,1:] = torch.sigmoid(logit)
        # 由概念流向图像
        adj_matrix[1:,0] = torch.sigmoid(logit)
        edge_index, edge_weight = dense_to_sparse(adj_matrix.to(x.device))
        x = self.conv1(x, edge_index, edge_weight=edge_weight)
        x = F.relu(x[0])
        logit = self.fc(x)
        return logit

class ConceptCLIP(nn.Module):
    def __init__(self,
        logit_scale_init_value=0.07,  # 原clip初始化
        device=None,
        class_predict='FC',
        use_adapter=True,
        ):
        super().__init__()

        self.device = device
        self.class_predict = class_predict
        self.use_adapter = use_adapter

        # BiomedCLIP
        model_name = "biomedclip_local"
        with open(project_path+"/BiomedCLIP/microsoft/checkpoints/open_clip_config.json", "r") as f:
            config = json.load(f)
            _MODEL_CONFIGS[model_name] = config["model_cfg"]
            preprocess_cfg = config["preprocess_cfg"]
        self.tokenizer = get_tokenizer(model_name)
        self.biomedclip, _, preprocess = create_model_and_transforms(
            model_name=model_name,
            pretrained=project_path+"/BiomedCLIP/microsoft/checkpoints/open_clip_pytorch_model.bin",
            **{f"image_{k}": v for k, v in preprocess_cfg.items()},
        )
        self.template = 'this is an ultrasonic image of a breast tumor'

        # 图像特征微调,分别对每种概念
        if self.use_adapter:
            self.ft_irs = CLIPAdapter(dim=512)
            self.ft_ncm = CLIPAdapter(dim=512)
            self.ft_hohe = CLIPAdapter(dim=512)
            self.ft_pf = CLIPAdapter(dim=512)
            self.ft_hh = CLIPAdapter(dim=512)
            self.ft_cla = CLIPAdapter(dim=512)
            self.ft_st = CLIPAdapter(dim=512)

        # 类别预测
        if self.class_predict == 'FC':
            self.fc = nn.Linear(7, 1)
        elif self.class_predict == 'CAT':
            self.fc = nn.Linear(512+7, 1)
        elif self.class_predict == 'Emb':
            self.fc = nn.Linear(512, 1)
        elif self.class_predict == 'GCN':
            self.gcn = GCN(512,1)

        # learnable temperature for contrastive loss
        # self.logit_scale = nn.Parameter(torch.log(torch.tensor(1/logit_scale_init_value)),requires_grad=True)
        self.logit_scale = nn.Parameter(torch.tensor([3.652,]), requires_grad=True) # 3.652对应用sigmoid来激活预测

    def init_xavier(self):
        # 初始化权重
        init_layer = []
        if self.use_adapter:
            init_layer += [self.ft_irs,self.ft_ncm,self.ft_hohe,self.ft_pf,self.ft_hh,self.ft_cla,self.ft_st]
        if (self.class_predict == 'FC')or(self.class_predict == 'CAT') or (self.class_predict == 'Emb'):
            init_layer += [self.fc]
        elif self.class_predict == 'GCN':
            init_layer += [self.gcn.fc]
        # init_layer = [self.fc]
        for layer in init_layer:
            for module in layer.modules():
                if isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)

    def forward(self,image,label=None,ic_index=None):
        b = image.shape[0]
        # 特征提取
        text_list = [self.template + l for l in BrEaST_Concept]
        text = self.tokenizer(text_list, context_length=256)
        text_embs = self.biomedclip.encode_text(text.to(self.device))
        image_embs = self.biomedclip.encode_image(image)

        # 图像特征微调
        if self.use_adapter:
            irs = self.ft_irs(image_embs)
            ncm = self.ft_ncm(image_embs)
            hohe = self.ft_hohe(image_embs)
            pf = self.ft_pf(image_embs)
            hh = self.ft_hh(image_embs)
            cla = self.ft_cla(image_embs)
            st = self.ft_st(image_embs)
        else:
            irs = image_embs
            ncm = image_embs
            hohe = image_embs
            pf = image_embs
            hh = image_embs
            cla = image_embs
            st = image_embs

        # normalized features
        irs = irs / irs.norm(dim=1, keepdim=True)
        ncm = ncm / ncm.norm(dim=1, keepdim=True)
        hohe = hohe / hohe.norm(dim=1, keepdim=True)
        pf = pf / pf.norm(dim=1, keepdim=True)
        hh = hh / hh.norm(dim=1, keepdim=True)
        cla = cla / cla.norm(dim=1, keepdim=True)
        st = st / st.norm(dim=1, keepdim=True)

        # concept logits calculate
        irs_s = self.compute_logits(irs,text_embs[0])
        ncm_s = self.compute_logits(ncm, text_embs[1])
        hohe_s = self.compute_logits(hohe, text_embs[2])
        pf_s = self.compute_logits(pf, text_embs[3])
        hh_s = self.compute_logits(hh, text_embs[4])
        cla_s = self.compute_logits(cla, text_embs[5])
        st_s = self.compute_logits(st, text_embs[6])

        concept_logit = torch.stack((irs_s,ncm_s,hohe_s,pf_s,hh_s,cla_s,st_s),dim=1)

        if ic_index is not None:
            soft_label = torch.clamp(label, min=0.001, max=0.999)
            concept_label_logit = torch.log(soft_label / (1 - soft_label))
            if isinstance(ic_index, tuple):
                for ic in ic_index:
                    concept_logit[:, ic] = concept_label_logit[ic]
            else:
                concept_logit[:, ic_index] = concept_label_logit[ic_index]

        # to class logit
        if self.class_predict == 'FC':
            class_logit = self.fc(concept_logit)
        elif self.class_predict == 'CAT':
            class_logit = self.fc(torch.cat((image_embs,concept_logit),dim=1))
        elif self.class_predict == 'Emb':
            feature = concept_logit[:,0].unsqueeze(1)*irs+concept_logit[:,1].unsqueeze(1)*ncm+\
                      concept_logit[:,2].unsqueeze(1)*hohe+concept_logit[:,3].unsqueeze(1)*pf+\
                      concept_logit[:,4].unsqueeze(1)*hh+concept_logit[:,5].unsqueeze(1)*cla+\
                      concept_logit[:,6].unsqueeze(1)*st
            class_logit = self.fc(feature)
        elif self.class_predict == 'GCN':
            class_logit = torch.zeros([b,1]).to(self.device)
            for i in range(b):
                node_feature = torch.cat((image_embs[i].unsqueeze(0),text_embs),dim=0)
                class_logit[i,0] = self.gcn(node_feature,concept_logit[i])

        return torch.cat([concept_logit,class_logit],dim=1)

    def compute_logits(self, img_emb, text_emb):
        logits_per_image = torch.matmul(img_emb, text_emb.t()) * (self.logit_scale.clamp(0, 4.6052)).exp()
        return logits_per_image
