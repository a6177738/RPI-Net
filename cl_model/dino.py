import torch
import os
from PIL import Image
from transformers import ViTModel, ViTFeatureExtractor
from sklearn.cluster import KMeans
import numpy as np

# 加载预训练的ViT模型和对应的特征提取器
model = ViTModel.from_pretrained('facebook/dino-vitb8', output_hidden_states=True)
model.eval()

# 加载特征提取器
feature_extractor = ViTFeatureExtractor.from_pretrained('facebook/dino-vitb8')

# 数据集路径
root = '../data/Dataset_BUSI_with_GT/malignant/'

for name in os.listdir(root):
    if name == '.DS_Store':
        continue  # 跳过此文件，继续下一个循环
    if "_mask" in name:
        continue

    # 加载并预处理图像
    image = Image.open(os.path.join(root, name)).resize((512, 512))
    inputs = feature_extractor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        hidden_states = outputs.hidden_states  # 获取所有层的输出

    # 使用第一个Transformer层的输出
    early_layer_output = hidden_states[1][:, 1:, :]  # 第0层是输入嵌入，第一层是第一个Transformer层的输出

    # 将嵌入展平为 (块数, 嵌入维度)
    patch_embeddings = early_layer_output.squeeze(0).detach().cpu().numpy()

    # 对图像块嵌入应用K-means聚类
    kmeans = KMeans(n_clusters=3, random_state=0).fit(patch_embeddings)
    labels = kmeans.labels_

    # 计算 num_patches 并重新设置 segmentation 的形状
    num_patches = int(np.sqrt(patch_embeddings.shape[0]))  # 计算patch数（通常为14x14）
    segmentation = labels.reshape(num_patches, num_patches)

    # 调整分割图的大小以匹配原始图像
    segmentation_resized = Image.fromarray((segmentation * 127).astype(np.uint8)).resize((224, 224), resample=Image.NEAREST)

    # 保存分割结果
    segmentation_resized.save('../data/Dataset_BUSI_with_GT/cl_predict/DINO/' + name)

