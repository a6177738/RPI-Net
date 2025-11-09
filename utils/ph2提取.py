import cv2
import os


def process_images(input_dir, output_dir):

    # 递归遍历输入目录中的所有文件和文件夹
    for root, dirs, files in os.walk(input_dir):
        for subdir in dirs:
            print(input_dir+subdir+'/'+subdir+'_lesion/'+subdir+'_lesion.bmp')
            img = cv2.imread(input_dir+subdir+'/'+subdir+'_lesion/'+subdir+'_lesion.bmp')  # 打印子目录名称
            cv2.imwrite(output_dir+subdir+'.png',img)
        break  # 只获取一级子目录，不进入子目录的子目录


if __name__ == '__main__':
    input_dir = 'data/dataph2/PH2/'
    output_dir = 'data/dataph2/ph2_ground/'
    process_images(input_dir, output_dir)