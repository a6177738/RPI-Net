import numpy as np
import cv2
import os
from scipy.ndimage import binary_fill_holes
from skimage.measure import regionprops

def calculate_mean_distance(region_pixels, center=(112, 112)):
    """
    计算每个区域到图像中心的平均距离。
    """
    distances = np.sqrt((region_pixels[:, 0] - center[0]) ** 2 + (region_pixels[:, 1] - center[1]) ** 2)
    return distances.mean()

def calculate_circularity(region_pixels):
    """
    计算区域的圆形度。
    """
    # 获取最小的包围圆
    contour = cv2.convexHull(region_pixels)
    perimeter = cv2.arcLength(contour, True)
    area = cv2.contourArea(contour)

    if perimeter == 0:
        return 0  # 避免除以0

    circularity = 4 * np.pi * (area / (perimeter ** 2))
    return circularity

def filter_foreground(img, min_area=500, circularity_threshold=0.6):
    """
    筛选分割结果中的前景区域，基于连通性、中心性和圆形度选择最优区域。
    """
    # 二值化处理
    _, binary_img = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY)

    # 连通区域分析
    num_objects, labels, stats, _ = cv2.connectedComponentsWithStats(binary_img, connectivity=8)

    # 筛选符合面积要求的区域
    valid_regions = []
    small_regions = []
    for i in range(1, num_objects):
        region_area = stats[i, cv2.CC_STAT_AREA]
        if region_area >= min_area:
            region_pixels = np.column_stack(np.where(labels == i))
            circularity = calculate_circularity(region_pixels)

            # 如果区域接近圆形，则保留
            if circularity >= circularity_threshold:
                valid_regions.append(i)
            else:
                small_regions.append(i)

    # 如果没有符合面积和圆形要求的区域，则选择较小的区域
    if not valid_regions:
        valid_regions = small_regions

    # 计算每个连通区域到图像中心的平均距离
    mean_distances = []
    for region in valid_regions:
        region_pixels = np.column_stack(np.where(labels == region))
        mean_distance = calculate_mean_distance(region_pixels)
        mean_distances.append(mean_distance)

    # 选择中心性最优的区域
    if mean_distances:
        best_region = valid_regions[np.argmin(mean_distances)]
        final_foreground = np.zeros_like(binary_img, dtype=np.uint8)
        final_foreground[labels == best_region] = 255
    else:
        final_foreground = np.zeros_like(binary_img, dtype=np.uint8)

    return final_foreground

def process_segmentation(segmentation):
    """
    处理原始分割结果和反转的分割结果，基于中心性和圆形度筛选最优区域。
    """
    original_filter = filter_foreground(segmentation)
    inverted_filter = filter_foreground(255 - segmentation)

    # 计算原始和反转前景区域到图像中心的平均距离
    original_dist = calculate_mean_distance(np.column_stack(np.where(original_filter > 0))) if np.any(original_filter > 0) else 448
    inverted_dist = calculate_mean_distance(np.column_stack(np.where(inverted_filter > 0))) if np.any(inverted_filter > 0) else 448

    # 选择距离中心更近的区域
    if original_dist <= inverted_dist:
        return original_filter
    else:
        return inverted_filter

# 路径设置
data_dir = "../data/ISIC2018/cl_out/mocov3cam_test/"
output_dir = '../data/ISIC2018/cl_filter/mocov3cam_test/'
os.makedirs(output_dir, exist_ok=True)

# 处理每张分割图像
for name in os.listdir(data_dir):
    if name == '.DS_Store':
        continue

    image_path = os.path.join(data_dir, name)
    segmentation_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

    # 处理分割图像
    processed_segmentation = process_segmentation(segmentation_image)

    final_foreground1 = (processed_segmentation > 127).astype(np.uint8)
    # 填充内部的0区域
    final_foreground = binary_fill_holes(final_foreground1).astype(np.uint8)

    # 恢复二值分割结果，前景为255
    final_foreground = final_foreground * 255

    # 保存处理后的结果
    output_path = os.path.join(output_dir, name)
    cv2.imwrite(output_path, final_foreground)

    print(f'Processed: {name}')
