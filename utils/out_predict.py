import torch
import time
import cv2

import numpy as np

from data17 import Data
from model_new import ResFCN
from sklearn.cluster import KMeans

from torch.autograd import Variable
from scipy.ndimage import binary_fill_holes


batch_size = 16
num_worker = 0
lr = 4e-3
momentum = 0.9
weight_decay = 0.0005
epochs  = 0
root= "../data/"

if __name__=='__main__':


    dataset = Data(root)
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_worker,
    )
    Net = ResFCN()#.cuda()
    checkpoint = torch.load('../check/280.pth', map_location="cpu")
    Net.load_state_dict(checkpoint, strict=True)

    Net.eval()
    for batch_i, (img,label1,label2,label3,label4,name) in enumerate(dataloader):
        start_time = time.time()
        batches_done = batch_i + 1
        img = Variable(img.float())#.cuda()
        label1 = Variable(label1.float()).unsqueeze(dim=1)
        label2 = Variable(label2.float()).unsqueeze(dim=1)
        label3 = Variable(label3.float()).unsqueeze(dim=1)
        label4 = Variable(label4.float()).unsqueeze(dim=1)


        mu, sigma1, sigma2, sigma3,sigma4 = Net(img,label1,label2,label3,label4)
        mu = mu.detach().numpy()
        sigma1 = sigma1.detach().numpy()
        sigma2 = sigma2.detach().numpy()
        sigma3 = sigma3.detach().numpy()
        sigma4 = sigma4.detach().numpy()

        for ni in range(mu.shape[0]):
            print(name[ni])
            cv2.imwrite('../data/predict_train/predict/'+name[ni], mu[ni]*255)
            cv2.imwrite('../data/predict_train/sigma1/' + name[ni], sigma1[ni]*255)
            cv2.imwrite('../data/predict_train/sigma2/' + name[ni], sigma2[ni]*255)
            cv2.imwrite('../data/predict_train/sigma3/' + name[ni], sigma3[ni]*255)
            cv2.imwrite('../data/predict_train/sigma4/' + name[ni], sigma4[ni]*255)



