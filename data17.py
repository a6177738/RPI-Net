import numpy as np
from torch.utils.data import Dataset
import torch
import os
import cv2
import random
from torchvision import transforms



class Data(Dataset):
    def __init__(self, root):
        self.root = root
        self.ids = list()
        self.gt_ids = list()
        self._imgpath = os.path.join('%s', 'ISIC2017/train_hair_remove/', '%s')
        self.pseulabel1 = os.path.join('%s', 'ISIC2017/cl_new_filter/mocov3cnn_train_conv1/', '%s')
        self.pseulabel2 = os.path.join('%s', 'ISIC2017/cl_new_filter/mocov2_train_conv1/', '%s')
        self.pseulabel3 = os.path.join('%s', 'ISIC2017/cl_new_filter/dino_train/', '%s')
        self.pseulabel4 = os.path.join('%s', 'ISIC2017/cl_new_filter/mocov3cam_train/', '%s')
        for line in os.listdir(root+"ISIC2017/train_hair_remove/"):
            if line == '.DS_Store':
                continue  # 跳过此文件，继续下一个循环


            # if label1.sum()<150000 or  label1.sum()>(255*224*224/0.85):
            #      continue
            # if label2.sum()<150000 or label2.sum()>(255*224*224/0.85):
            #     continue

            self.ids.append((root, line.strip()))
            self.gt_ids.append((root, line.strip()))

    def __getitem__(self, index):
        img_id = self.ids[index]
        img = cv2.imread(self._imgpath % img_id, cv2.IMREAD_COLOR)
        gt_id = self.gt_ids[index]
        label1 = cv2.imread(self.pseulabel1 % gt_id,0)
        label2 = cv2.imread(self.pseulabel2 % gt_id,0)
        label3 = cv2.imread(self.pseulabel3 % gt_id,0)
        label4 = cv2.imread(self.pseulabel4 % gt_id,0)

        img = cv2.resize(img,(224,224))
        img = torch.tensor(img / 255.0).permute(2, 0, 1).unsqueeze(0).float()
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        img = normalize(img.squeeze(0))
        label1 = cv2.resize(label1,(224,224))/255
        label2 = cv2.resize(label2,(224,224))/255
        label3 = cv2.resize(label3,(224,224))/255
        label4 = cv2.resize(label4,(224,224))/255

        return (img,label1,label2,label3,label4,img_id[1])
    def __len__(self):
        return len(self.ids)