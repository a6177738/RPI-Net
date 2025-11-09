import torch
import numpy as np
import cv2
import os
from scipy.ndimage import binary_fill_holes

def filter_foreground(img):
        # Binary thresholding
        region = cv2.threshold(img, 30, 255, cv2.THRESH_BINARY)[1]

        num_objects, labels, stats, centroids = cv2.connectedComponentsWithStats(region, connectivity=8)

        # 1. 筛选出像素数量大于等于400的区域
        foreground_indices = []
        small_region_indices = []  # 用于存储小于400像素的区域
        for i in range(1, num_objects):  # 从1开始，0是背景
            if stats[i, cv2.CC_STAT_AREA] >= 500:
                foreground_indices.append(i)
            else:
                small_region_indices.append(i)

        # 2. 计算每个连通区域的均值距离
        mean_distances = []
        if len(foreground_indices) > 0:
            for i in foreground_indices:
                # 获取当前区域的所有像素坐标
                region_pixels = np.column_stack(np.where(labels == i))

                # 计算每个像素到图像中心(112, 112)的距离
                distances = np.sqrt((region_pixels[:, 0] - 112) ** 2 + (region_pixels[:, 1] - 112) ** 2)

                # 计算距离的均值
                mean_distance = distances.mean()
                mean_distances.append(mean_distance)
        else:
            # 如果没有符合条件的前景，选择小于400像素的区域
            for i in small_region_indices:
                region_pixels = np.column_stack(np.where(labels == i))
                distances = np.sqrt((region_pixels[:, 0] - 112) ** 2 + (region_pixels[:, 1] - 112) ** 2)
                mean_distance = distances.mean()
                mean_distances.append(mean_distance)
            foreground_indices = small_region_indices  # 使用小区域作为候选前景

        # 3. 选择均值距离最小的区域作为唯一前景
        if len(mean_distances) > 0:
            best_region_index = foreground_indices[np.argmin(mean_distances)]

            # 创建一个新图像，只保留最优区域
            final_foreground = np.zeros_like(region, dtype=np.uint8)
            final_foreground[labels == best_region_index] = 255
        else:
            final_foreground = np.zeros_like(region, dtype=np.uint8)  # 如果没有符合条件的前景，返回全黑

        final_foreground = (final_foreground > 127).astype(np.uint8)

        # 填充内部的0区域
        final_foreground = binary_fill_holes(final_foreground).astype(np.uint8)

        return final_foreground



@torch.no_grad()
def evaluate_isic(img_dir):
    np.set_printoptions(threshold=10000)

    # Load and preprocess images
    img_path = os.path.join(img_dir)
    img = cv2.resize(cv2.imread(img_path, cv2.IMREAD_GRAYSCALE), (224, 224))

    cv2.imwrite('111.png',img)
    # if img.sum()>(224*224*255/0.8) or img.sum()<255*600:
    #     continue

    final_foreground = filter_foreground(img)
    #cv2.imwrite('filter_cycle2/'+filename, final_foreground0)
    #


    cv2.imwrite('test12715.png', final_foreground)


if __name__ == "__main__":
    evaluate_isic("predict_result/train_predict/ISIC_0012715.jpg")
