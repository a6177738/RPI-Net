import torch
import numpy as np
import cv2
import os
from scipy.ndimage import binary_fill_holes


def filter_foreground(img):
    thre =  img[np.where(img>60)].mean()
    if thre>115:
        thre = 115
    region = cv2.threshold(img, thre, 255, cv2.THRESH_BINARY)[1]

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
        final_foreground = (region > 120).astype(np.uint8)  # 如果没有符合条件的前景，返回全黑

    final_foreground = (final_foreground > 127).astype(np.uint8)

    # 填充内部的0区域
    final_foreground = binary_fill_holes(final_foreground).astype(np.uint8)

    return final_foreground


def dice_coefficient(y_pred, y_true):
    """Calculate the Dice coefficient."""
    intersection = np.sum(y_true * y_pred)
    return 2 * intersection / (np.sum(y_true) + np.sum(y_pred))


def jaccard_coefficient(y_pred, y_true):
    """Calculate the Jaccard coefficient (IoU)."""
    intersection = np.sum(y_true * y_pred)
    union = np.sum(y_true) + np.sum(y_pred) - intersection
    return intersection / union


def specificity(y_pred, y_true):
    """Calculate the Specificity (TN / (TN + FP))."""
    true_negative = np.sum((1 - y_true) * (1 - y_pred))
    false_positive = np.sum(1 - y_true)
    return true_negative / false_positive


@torch.no_grad()
def evaluate_isic(img_dir, label_dir):
    np.set_printoptions(threshold=10000)
    total_dice, total_jaccard, total_specificity, total_recall = 0, 0, 0, 0
    correct_pixels, total_pixels = 0, 0
    num_images = 0

    for labelname in os.listdir(label_dir):
        if labelname == '.DS_Store':
            continue
        filename = labelname.replace('_segmentation.png','.jpg')

        # Load and preprocess images
        img_path = os.path.join(img_dir, filename)
        label_path = os.path.join(label_dir, labelname)
        prediction = cv2.resize(cv2.imread(img_path, cv2.IMREAD_GRAYSCALE), (224, 224))

        # 调用 filter_foreground 提取前景
        prediction2 = filter_foreground(prediction)  # 这是最终的前景区域

        # foreg_other 是 prediction1 中除了前景区域的部分
        #foreg_other = prediction1 - prediction2  # 这是前景之外的其他部分，即背景

        # 阈值设定
        # thre = prediction[np.where(prediction > 15)].mean()
        # thre = 110 if thre + 40 > 110 else 100

        # 提取背景：阈值小于 thre 的区域
        background_mask = ((prediction < 107) & (prediction2 < 107)).astype(np.uint8) * 255

        thre = prediction[np.where(prediction > 170)].mean()
        # if thre.sum() < 20:
        #     thre = 120
        # if thre > 197:
        #     thre = 197

        # 提取 foreg_other，表示除去前景的部分
        foreg_other = cv2.threshold(prediction, thre, 255, cv2.THRESH_BINARY)[1] - prediction2

        # 将 foreg_other 中值为 255 的区域视为背景
        foreg_other_as_background = (foreg_other == 255).astype(np.uint8) * 255

        # 将背景 mask 和 foreg_other_as_background 组合，生成最终的背景
        train_b = 255 - np.maximum(background_mask, foreg_other_as_background)

        # 将 `prediction2` 保存为前景，`train_b` 保存为背景
        cv2.imwrite('data/cycle1/cycle1_train_p/' + filename, prediction2 * 255)  # 保存前景
        cv2.imwrite('data/cycle1/cycle1_train_b/' + filename, train_b)

        label = cv2.resize(cv2.imread(label_path, cv2.IMREAD_GRAYSCALE), (224, 224))/255
        label = cv2.threshold(label, 0.5, 1, cv2.THRESH_BINARY)[1]

        # Metrics calculation
        dice = dice_coefficient(prediction, label)
        jaccard = dice / (2 - dice)
        total_jaccard += jaccard
        total_specificity += specificity(prediction, label)
        total_dice += dice

        predicted_pos = np.sum(prediction >= 0.5)
        true_pos = np.sum(label[prediction >= 0.5] == 1)
        total_recall += true_pos / np.sum(label)

        predicted_neg = np.sum(prediction < 0.5)
        true_neg = np.sum(label[prediction < 0.5] == 0)

        correct_pixels += (true_pos + true_neg)
        total_pixels += (predicted_pos + predicted_neg)
        num_images += 1

    avg_accuracy = correct_pixels / total_pixels
    avg_dice = total_dice / num_images
    avg_jaccard = total_jaccard / num_images
    avg_specificity = total_specificity / num_images
    avg_recall = total_recall / num_images

    print(f"Average Accuracy: {avg_accuracy:.4f}, Dice: {avg_dice:.4f}, "
          f"Jaccard: {avg_jaccard:.4f}, Specificity: {avg_specificity:.4f}, "
          f"Recall: {avg_recall:.4f}")


if __name__ == "__main__":
    evaluate_isic("data/cycle1/cycle1_train/", 'data/ISIC-2017_Training_Part1_GroundTruth/')
