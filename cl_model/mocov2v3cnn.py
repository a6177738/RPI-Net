import torch
import cv2
import os
import torchvision.models as tm
import numpy as np
import torch.nn as nn
from torchvision import transforms
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

model = tm.resnet50(pretrained=False)
checkpoint = torch.load('../cl_check/moco_v2_800ep_pretrain.pth.tar', map_location="cpu")
model.load_state_dict(checkpoint['state_dict'], strict=False)
model.eval()



# 提取 ResNet50 的第一层输出
class FirstLayerFeatureExtractor(nn.Module):
    def __init__(self, original_model):
        super(FirstLayerFeatureExtractor, self).__init__()
        # ResNet50 的第一层包括 conv1, bn1, relu, maxpool
        self.features = nn.Sequential(
            original_model.conv1,
            original_model.bn1,
            original_model.relu,
            original_model.maxpool,
            original_model.layer1
        )

    def forward(self, x):
        x = self.features(x)
        return x


# 使用第一层提取器
feature_extractor = FirstLayerFeatureExtractor(model)

root = '../data/Dataset_BUSI_with_GT/malignant/'

for name in os.listdir(root):
    if name == '.DS_Store':
        continue  # 跳过此文件，继续下一个循环

    if "_mask" in name:
        continue
    # 读取和预处理图像
    img = cv2.imread(root+name)
    img = cv2.resize(img, (224, 224))
    img_tensor = torch.tensor(img / 255.0).permute(2, 0, 1).unsqueeze(0).float()

    # 归一化，与训练时保持一致
    normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    img_tensor = normalize(img_tensor.squeeze(0)).unsqueeze(0)

    # 获取第一层的输出特征图
    with torch.no_grad():
        feature_map = feature_extractor(img_tensor)

    # 将特征图展平为二维 (像素数量, 特征维度)
    # 假设特征图的维度是 (1, C, H, W)
    feature_map = feature_map.squeeze(0).permute(1, 2, 0).reshape(-1, feature_map.size(1))

    # 使用 K-means 聚类
    kmeans = KMeans(n_clusters=2, random_state=0).fit(feature_map.cpu().numpy())

    # 将聚类结果转换为图像分割掩码
    segmentation = kmeans.labels_.reshape(56, 56)  # 还原为图像尺寸
    # 如果你想将分割结果重新映射到输入图像的尺寸，可以使用插值或上采样
    segmentation_resized = cv2.resize(segmentation.astype(np.uint8), (224, 224), interpolation=cv2.INTER_NEAREST)

    cv2.imwrite('../data/Dataset_BUSI_with_GT/cl_predict/mocov2/'+str(name),segmentation_resized*255)
