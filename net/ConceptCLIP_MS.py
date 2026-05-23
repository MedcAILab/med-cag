import torch
from torch import nn
from net.CLIPAdapter import CLIPAdapter
from config import project_path,Appendix_Concept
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

class ConceptCLIP_MS(nn.Module):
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
        self.template = 'this is a CT image of an appendix'


        # 图像特征微调,分别对每种概念
        if self.use_adapter:
            self.ft_eiln = CLIPAdapter(dim=512)
            self.ft_tcw = CLIPAdapter(dim=512)
            self.ft_gic = CLIPAdapter(dim=512)
            self.ft_goc = CLIPAdapter(dim=512)
            self.ft_cic = CLIPAdapter(dim=512)
            self.ft_flu = CLIPAdapter(dim=512)

        # 类别预测
        if self.class_predict == 'FC':
            self.fc = nn.Linear(6, 1)
        elif self.class_predict == 'CAT':
            self.fc = nn.Linear(512+6, 1)
        elif self.class_predict == 'Emb':
            self.fc = nn.Linear(512, 1)
        elif self.class_predict == 'GCN':
            self.gcn = GCN(512,1)


        # learnable temperature for contrastive loss
        # self.logit_scale = nn.Parameter(torch.log(torch.tensor(1/logit_scale_init_value)),requires_grad=True) #原CLIP
        self.logit_scale = nn.Parameter(torch.tensor([3.652,]), requires_grad=True) # 3.652对应用sigmoid来激活预测

    def init_xavier(self):
        # 初始化权重
        init_layer = []
        if self.use_adapter:
            init_layer += [self.ft_eiln, self.ft_tcw, self.ft_gic, self.ft_goc, self.ft_cic, self.ft_flu]
        if (self.class_predict == 'FC') or (self.class_predict == 'CAT') or (self.class_predict == 'Emb'):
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
        # 概念文本
        text_list = [self.template + l for l in Appendix_Concept]
        # 模板文本
        text = self.tokenizer(text_list, context_length=256)
        text_embs = self.biomedclip.encode_text(text.to(self.device))
        image_embs = self.get_embeddings(image)

        # 图像特征微调
        if self.use_adapter:
            eiln = self.ft_eiln(image_embs)
            tcw = self.ft_tcw(image_embs)
            gic = self.ft_gic(image_embs)
            goc = self.ft_goc(image_embs)
            cic = self.ft_cic(image_embs)
            flu = self.ft_flu(image_embs)
        else:
            eiln = image_embs
            tcw = image_embs
            gic = image_embs
            goc = image_embs
            cic = image_embs
            flu = image_embs

        # normalized features
        eiln = eiln / eiln.norm(dim=1, keepdim=True)
        tcw = tcw / tcw.norm(dim=1, keepdim=True)
        gic = gic / gic.norm(dim=1, keepdim=True)
        goc = goc / goc.norm(dim=1, keepdim=True)
        cic = cic / cic.norm(dim=1, keepdim=True)
        flu = flu / flu.norm(dim=1, keepdim=True)

        # concept logits calculate
        eiln_s = self.compute_logits(eiln,text_embs[0])
        tcw_s = self.compute_logits(tcw, text_embs[1])
        gic_s = self.compute_logits(gic, text_embs[2])
        goc_s = self.compute_logits(goc, text_embs[3])
        cic_s = self.compute_logits(cic, text_embs[4])
        flu_s = self.compute_logits(flu, text_embs[5])

        concept_logit = torch.stack((eiln_s,tcw_s,gic_s,goc_s,cic_s,flu_s),dim=1)

        if ic_index is not None:
            soft_label = torch.clamp(label, min=0.001, max=0.999)
            concept_label_logit = torch.log(soft_label / (1 - soft_label))
            if isinstance(ic_index, tuple):
                for ic in ic_index:
                    concept_logit[:, ic] = concept_label_logit[ic]
            else:
                concept_logit[:,ic_index] = concept_label_logit[ic_index]

        # to class logit
        if self.class_predict == 'FC':
            class_logit = self.fc(concept_logit)
        elif self.class_predict == 'CAT':
            class_logit = self.fc(torch.cat((image_embs,concept_logit),dim=1))
        elif self.class_predict == 'Emb':
            feature = eiln_s.unsqueeze(1)*eiln+tcw_s.unsqueeze(1)*tcw+gic_s.unsqueeze(1)*gic+\
                      goc_s.unsqueeze(1)*goc+cic_s.unsqueeze(1)*cic+flu_s.unsqueeze(1)*flu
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

    def get_embeddings(self,images):
        B,C,D,H,W = images.shape
        image_embeds = []
        # 得到每个三维图像的embedding
        for b in range(B):
            image = images[b].permute(1, 0, 2, 3)
            # 获取每层图像特征
            slice_embeds = self.biomedclip.encode_image(image)
            # 对slice特征结合
            # image_embed = self.embpool(slice_embeds.float())[0]
            image_embed = torch.mean(slice_embeds,dim=0)
            image_embeds.append(image_embed)
        images_embeds = torch.stack(image_embeds,dim=0)
        return images_embeds
