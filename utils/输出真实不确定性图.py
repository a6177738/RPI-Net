import cv2
import numpy as np
import os

source1 = '../data/ISIC2018/cl_filter/mocov3cam_test/'
source2 = '../data/ISIC2018/cl_filter/mocov3cnn_test/'
source3 = '../data/ISIC2018/cl_filter/mocov2_test/'
source4 = '../data/ISIC2018/cl_filter/dino_test/'
source5 = "../data/ISIC2018/ISIC2018_Test_GroundTruth/"

map = np.zeros((224,224,3))
for name in os.listdir(source1):
    if name == ".DS_Store":
        continue
    # 读取伪标签和ground truth图片
    pseudo_label1 = cv2.imread(source1+name, cv2.IMREAD_GRAYSCALE)
    pseudo_label2 = cv2.imread(source2+name, cv2.IMREAD_GRAYSCALE)
    pseudo_label3 = cv2.imread(source3+name, cv2.IMREAD_GRAYSCALE)
    pseudo_label4 = cv2.imread(source4+name, cv2.IMREAD_GRAYSCALE)
    ground_truth = cv2.imread(source5+name.replace('.jpg','_segmentation.png'), cv2.IMREAD_GRAYSCALE)

    # 调整伪标签和ground truth的大小到224x224
    pseudo_label_resized1 = cv2.resize(pseudo_label1, (224, 224), interpolation=cv2.INTER_NEAREST)
    pseudo_label_resized2 = cv2.resize(pseudo_label2, (224, 224), interpolation=cv2.INTER_NEAREST)
    pseudo_label_resized3 = cv2.resize(pseudo_label3, (224, 224), interpolation=cv2.INTER_NEAREST)
    pseudo_label_resized4 = cv2.resize(pseudo_label4, (224, 224), interpolation=cv2.INTER_NEAREST)
    ground_truth_resized = cv2.resize(ground_truth, (224, 224), interpolation=cv2.INTER_NEAREST)

    # 对伪标签和ground truth进行二值化
    _, pseudo_label_binary1 = cv2.threshold(pseudo_label_resized1, 127, 255, cv2.THRESH_BINARY)
    _, pseudo_label_binary2 = cv2.threshold(pseudo_label_resized2, 127, 255, cv2.THRESH_BINARY)
    _, pseudo_label_binary3 = cv2.threshold(pseudo_label_resized3, 127, 255, cv2.THRESH_BINARY)
    _, pseudo_label_binary4 = cv2.threshold(pseudo_label_resized4, 127, 255, cv2.THRESH_BINARY)
    _, ground_truth_binary = cv2.threshold(ground_truth_resized, 127, 255, cv2.THRESH_BINARY)


    # 确保两个图片的尺寸相同
    if pseudo_label_binary1.shape != ground_truth_binary.shape:
        raise ValueError("The shape of pseudo label and ground truth must be the same")

    # 生成不匹配的位置输出为255，匹配的位置输出为0的图片
    diff_image1 = np.where(pseudo_label_binary1 == ground_truth_binary, 0, 255).astype(np.uint8)
    diff_image2 = np.where(pseudo_label_binary2 == ground_truth_binary, 0, 255).astype(np.uint8)
    diff_image3 = np.where(pseudo_label_binary3 == ground_truth_binary, 0, 255).astype(np.uint8)
    diff_image4 = np.where(pseudo_label_binary4 == ground_truth_binary, 0, 255).astype(np.uint8)

    # 保存结果图片
    cv2.imwrite('../data/ISIC2018/predict_out/aulreduce01/uncermapcam/'+name, diff_image1)
    cv2.imwrite('../data/ISIC2018/predict_out/aulreduce01/uncermapmov3cnn/'+name, diff_image2)
    cv2.imwrite('../data/ISIC2018/predict_out/aulreduce01/uncermapmov2/'+name, diff_image3)
    cv2.imwrite('../data/ISIC2018/predict_out/aulreduce01/uncermapdino/'+name, diff_image4)
