import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3,4,5'
import torch
from tqdm import tqdm
from net import ConceptCLIP_MS
from dataset_3d import Dataset
import numpy as np
from diy_fuction import metrics
from torch.optim.lr_scheduler import CosineAnnealingLR
from net.loss import CombineLoss

def train_epoch(epoch,epochs,device):
    model.train()
    model.biomedclip.text.eval()
    # 查看学习率
    for param_group in optimizer.param_groups:
        print("learning rate: {}".format(param_group["lr"]))
    # 冻结部分模型参数
    for name, param in model.named_parameters():
        if "biomedclip.text" in name:
            param.requires_grad = False
    loop = tqdm(train_dataloader,desc='Train')
    loss_list = []
    for sample in loop:
        datas = sample["image"]
        labels = sample["labels"]
        logits = model(datas.to(device))
        loss = myloss(logits,(labels.float()).to(device))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        loss_list.append(loss.item())
        train_loss = np.average(loss_list)
        loop.set_description(f'Epoch[{epoch}/{epochs}]')
        loop.set_postfix(loss=str(round(train_loss,5)))
    return train_loss

def valid_epoch(epoch,epochs,device):
    # put model into eval mode
    model.eval()
    with torch.no_grad():
        loop = tqdm(valid_dataloader,desc='Valid')
        loss_list = []
        pros_dict = {'EILN':[],'TCW':[],'GIC':[],'GOC':[],'CIC':[],'FLU':[],'CLASS':[]}
        labels_dict = {'EILN':[],'TCW':[],'GIC':[],'GOC':[],'CIC':[],'FLU':[],'CLASS':[]}
        for sample in loop:
            datas = sample["image"]
            labels = sample["labels"]
            logits = model(datas.to(device))
            loss = myloss(logits, (labels.float()).to(device))
            for i,c in enumerate(pros_dict.keys()):
                pros_dict[c].append((logits[0,i].sigmoid()).cpu())
                labels_dict[c].append(labels[0,i])
            loss_list.append(loss.item())
            val_loss = np.average(loss_list)
            loop.set_description(f'Epoch[{epoch}/{epochs}]')
            loop.set_postfix(loss=val_loss)
        auc_dict, acc_dict, sen_dict, spe_dict, best_th_dict = metrics(pros_dict, labels_dict)
    return val_loss, auc_dict, acc_dict, sen_dict, spe_dict, best_th_dict

def test_epoch(epoch,epochs,device):
    # put model into eval mode
    model.eval()
    with torch.no_grad():
        loop = tqdm(test_dataloader,desc='Test')
        loss_list = []
        pros_dict = {'EILN': [], 'TCW': [], 'GIC': [], 'GOC': [], 'CIC': [], 'FLU': [], 'CLASS': []}
        labels_dict = {'EILN': [], 'TCW': [], 'GIC': [], 'GOC': [], 'CIC': [], 'FLU': [], 'CLASS': []}
        for sample in loop:
            datas = sample["image"]
            labels = sample["labels"]
            logits = model(datas.to(device))
            loss = myloss(logits, (labels.float()).to(device))
            for i,c in enumerate(pros_dict.keys()):
                pros_dict[c].append((logits[0,i].sigmoid()).cpu())
                labels_dict[c].append(labels[0,i])
            loss_list.append(loss.item())
            val_loss = np.average(loss_list)
            loop.set_description(f'Epoch[{epoch}/{epochs}]')
            loop.set_postfix(loss=val_loss)
        auc_dict, acc_dict, sen_dict, spe_dict, best_th_dict = metrics(pros_dict, labels_dict)
    return val_loss, auc_dict, acc_dict, sen_dict, spe_dict, best_th_dict

def begin_training(device,
                   RESUME,
                   epochs,
                   batch_size,
                   start_lr,
                   checkpoint_path,
                   best_loss_path,
                   best_score_path,
                   data_dir,
                   train_path,
                   valid_path,
                   test_path):

    # define global variables
    global train_dataloader, valid_dataloader, test_dataloader, model, optimizer, scheduler, myloss

    # train dataloader
    train_dataset = Dataset(root=data_dir,label_path=train_path,is_train=True)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
    )

    # valid dataloader
    valid_dataset = Dataset(root=data_dir,label_path=valid_path,is_train=False)
    valid_dataloader = torch.utils.data.DataLoader(
        valid_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # test dataloader
    test_dataset = Dataset(root=data_dir,label_path=test_path,is_train=False)
    test_dataloader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    # set model
    model = ConceptCLIP_MS(device=device, class_predict='FC', use_adapter=False)
    model = model.to(device)
    model.init_xavier()

    # set optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=start_lr, weight_decay=1e-4)

    # set loss
    myloss = CombineLoss(c_w=0.2,y_w=1.0,c_loss='bce',y_loss='bce')

    if RESUME:
        print('断点恢复')
        checkpoint = torch.load(checkpoint_path, map_location=device,weights_only=False)  # 加载断点
        model.load_state_dict(checkpoint['net'])  # 加载模型可学习参数
        optimizer.load_state_dict(checkpoint['optimizer'])  # 加载优化器参数
        print(optimizer)
        start_epoch = checkpoint['epoch'] + 1  # 设置开始的epoch
        min_loss = checkpoint['min_loss']
        best_score = checkpoint['best_score']
        print('之前已经训练到epoch=', start_epoch - 1)
        print('min_loss:', min_loss)
        print('best_score:',best_score)
    else:
        print("从头训练")
        start_epoch = 0

    # set scheduler
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=0.0, last_epoch=start_epoch-1)

    # load model for valid/test
    # model.load_state_dict(torch.load(best_score_path,map_location=device))

    for epoch in range(start_epoch, epochs):
        print("Starting epoch {}".format(epoch))

        train_loss = train_epoch(epoch,epochs,device=device)
        valid_loss,auc_dict,acc_dict,sen_dict,spe_dict,best_th_dict = valid_epoch(epoch,epochs,device=device)
        test_loss, test_auc_dict, test_acc_dict, test_sen_dict, test_spe_dict, test_best_th_dict = test_epoch(epoch,epochs,device=device)
        scheduler.step()

        print("===> train loss: {:.4f}".format(train_loss))
        print("===> valid_loss: {:.4f}".format(valid_loss))
        print("===> valid_auc:", auc_dict)
        print("===> valid_acc:", acc_dict)
        print("===> valid_sen:", sen_dict)
        print("===> valid_spe:", spe_dict)
        print("===> valid_th:", best_th_dict)
        print("===> test_auc:", test_auc_dict)
        print("===> test_acc:", test_acc_dict)
        print("===> test_sen:", test_sen_dict)
        print("===> test_spe:", test_spe_dict)
        print("===> test_th:", test_best_th_dict)

        print("===> valid classify auc:{:.4f},acc:{:.4f},sen:{:.4f},spe:{:.4f}"\
              .format(auc_dict['CLASS'],acc_dict['CLASS'],sen_dict['CLASS'],spe_dict['CLASS']))
        print("===> test classify auc:{:.4f},acc:{:.4f},sen:{:.4f},spe:{:.4f}" \
              .format(test_auc_dict['CLASS'], test_acc_dict['CLASS'], test_sen_dict['CLASS'], test_spe_dict['CLASS']))

        concepts_auc = []
        concepts_acc = []
        concepts_sen = []
        concepts_spe = []
        for c in auc_dict.keys():
            if c != 'CLASS':
                concepts_auc.append(auc_dict[c])
                concepts_acc.append(acc_dict[c])
                concepts_sen.append(sen_dict[c])
                concepts_spe.append(spe_dict[c])
        print("===> vaid concept auc:{:.4f},acc:{:.4f},sen:{:.4f},spe:{:.4f}"\
              .format(np.average(concepts_auc), np.average(concepts_acc), np.average(concepts_sen), np.average(concepts_spe)))
        concepts_auc = []
        concepts_acc = []
        concepts_sen = []
        concepts_spe = []
        for c in test_auc_dict.keys():
            if c != 'CLASS':
                concepts_auc.append(test_auc_dict[c])
                concepts_acc.append(test_acc_dict[c])
                concepts_sen.append(test_sen_dict[c])
                concepts_spe.append(test_spe_dict[c])
        print("===> test concept auc:{:.4f},acc:{:.4f},sen:{:.4f},spe:{:.4f}"\
              .format(np.average(concepts_auc), np.average(concepts_acc), np.average(concepts_sen), np.average(concepts_spe)))


        # 保存验证集loss最低模型
        if epoch == 0:
            min_loss = valid_loss
        else:
            if valid_loss < min_loss:
                min_loss = valid_loss
                torch.save(model.state_dict(), best_loss_path)
                print('best loss model save', best_loss_path)

        # 保存验证集性能最高模型
        score = auc_dict['CLASS']
        if epoch == 0:
            best_score = score
        else:
            if score > best_score:
                best_score = score
                torch.save(model.state_dict(), best_score_path)
                print('best score model save', best_score_path)

        # 断点保存
        checkpoint = {
            "net": model.state_dict(),
            'optimizer': optimizer.state_dict(),
            "epoch": epoch,
            'min_loss': min_loss,
            'best_score': best_score,
        }
        torch.save(checkpoint, checkpoint_path)

        print("checkpoint save",checkpoint_path)
        print('*************************')

if __name__ == '__main__':
    global model_name
    model_name = "bce"
    begin_training(device=torch.device("cuda:4"),
                   RESUME=False,
                   epochs=100,
                   batch_size=32,
                   start_lr=1e-4,
                   checkpoint_path="./checkpoints/BiomedSgiLIP/New_split_checkpoint_"+model_name+".pth",  # TODO: 请根据实际环境修改路径
                   best_loss_path='./checkpoints/BiomedSgiLIP/New_split_bestloss_'+model_name+".pth",  # TODO: 请根据实际环境修改路径
                   best_score_path='./checkpoints/BiomedSgiLIP/New_split_bestauc_'+model_name+".pth",  # TODO: 请根据实际环境修改路径
                   data_dir='./data/image',  # TODO: 请根据实际环境修改路径
                   train_path='./data/new_train-concept-label.csv',  # TODO: 请根据实际环境修改路径
                   valid_path='./data/new_valid-concept-label.csv',  # TODO: 请根据实际环境修改路径
                   test_path='./data/test-concept-label.csv',)  # TODO: 请根据实际环境修改路径
