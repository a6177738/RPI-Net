import torch
import os
from PIL import Image
from transformers import ViTFeatureExtractor, ViTModel
from sklearn.cluster import KMeans
import numpy as np

# 加载预训练的MoCo v3 ViT模型权重
model = ViTModel.from_pretrained('google/vit-base-patch16-224')
checkpoint = torch.load('../cl_check/vit-b-300ep.pth.tar', map_location='cpu')
model.load_state_dict(checkpoint['state_dict'], strict=False)
model.eval()

# 加载对应的特征提取器
feature_extractor = ViTFeatureExtractor.from_pretrained('google/vit-base-patch16-224')

root = '../data/Dataset_BUSI_with_GT/malignant/'

for name in os.listdir(root):
    if name == '.DS_Store':
        continue  # 跳过此文件，继续下一个循环
    if "_mask" in name:
        continue

    # 加载并预处理图像
    image = Image.open(os.path.join(root, name)).resize((224, 224))
    inputs = feature_extractor(images=image, return_tensors="pt")

    with torch.no_grad():
        outputs = model(**inputs)
        patch_embeddings = outputs.last_hidden_state[:, 1:, :]  # 排除类标记

    # 将嵌入展平为 (块数, 嵌入维度)
    patch_embeddings = patch_embeddings.squeeze(0).detach().cpu().numpy()

    # 对图像块嵌入应用K-means聚类
    kmeans = KMeans(n_clusters=2, random_state=0).fit(patch_embeddings)
    labels = kmeans.labels_

    # 将标签重新映射到块的空间布局
    patch_size = 16  # ViT模型的块大小
    h, w = image.size[1] // patch_size, image.size[0] // patch_size
    segmentation = labels.reshape(h, w)

    # 调整分割图的大小以匹配原始图像
    segmentation_resized = Image.fromarray((segmentation * 255).astype(np.uint8)).resize(image.size, resample=Image.NEAREST)

    # 保存分割结果
    save_path = os.path.join('../data/Dataset_BUSI_with_GT/cl_predict/mocov3vit/', name)
    segmentation_resized.save(save_path)
