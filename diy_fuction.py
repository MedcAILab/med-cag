from sklearn.metrics import roc_curve, auc, confusion_matrix
import numpy as np

def metrics(pros_dict,labels_dict):
    auc_dict = {}
    acc_dict = {}
    sen_dict = {}
    spe_dict = {}
    best_th_dict = {}
    for concept in labels_dict.keys():
        preds = np.array(pros_dict[concept])
        gts = np.array(labels_dict[concept])
        fpr, tpr, th = roc_curve(gts, preds)
        auc_dict[concept] = auc(fpr, tpr)
        best_th = best_youden_threshold(fpr, tpr, th)
        best_th_dict[concept] = best_th
        preds[preds>=best_th] = 1
        preds[preds<best_th] = 0
        confusion = confusion_matrix(gts, preds)
        tp = confusion[1, 1]
        tn = confusion[0, 0]
        fp = confusion[0, 1]
        fn = confusion[1, 0]
        acc_dict[concept] = (tp + tn) / float(tp + tn + fp + fn)
        sen_dict[concept] = tp / float(tp + fn)
        spe_dict[concept] = tn / float(tn + fp)
    return auc_dict,acc_dict,sen_dict,spe_dict,best_th_dict

def best_youden_threshold(fpr, tpr, threshold):
    # 约登指数最佳的阈值
    y = tpr - fpr
    youden_index = np.argmax(y)
    best_th = threshold[youden_index]
    return best_th

