import os
import torchvision
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import random
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from acc_ass import SegmentationMetric, Evalue
import matplotlib.pyplot as plt
from datasets import TrainDataset, TestDataset, StitchingDataset
from utils import (Nptranspose, Stitching_Nptranspose, Rotation, H_Mirror, V_Mirror)
from skimage import io
from osgeo import gdal
import re

def gettifinfo(tifpath):
    ds = gdal.Open(tifpath)
    im_data = ds.ReadAsArray()
    im_geotrans = ds.GetGeoTransform()
    im_proj = ds.GetProjection()
    im_width = ds.RasterXSize
    im_height = ds.RasterYSize
    return im_geotrans, im_proj, im_width, im_height, im_data


def numpy2tif(parameter1_im_data, path, im_geotrans, im_proj, im_width, im_height, num_bands):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    driver = gdal.GetDriverByName("GTiff")
    # 创建数据集时，num_bands 设置为 1，因为我们只有一个波段
    dataset = driver.Create(path, im_width, im_height, 1, gdal.GDT_Byte, options=["INTERLEAVE=BAND"])
    if dataset is None:
        raise FileNotFoundError(f"无法创建文件：{path}")
    dataset.SetGeoTransform(im_geotrans)
    dataset.SetProjection(im_proj)

    # 由于只有一个波段，我们直接写入数据，不需要循环
    band = dataset.GetRasterBand(1)
    # 确保 parameter1_im_data 是二维数组
    if parameter1_im_data.ndim != 2:
        raise ValueError(f"parameter1_im_data must be 2D, but got {parameter1_im_data.ndim}D")
    band.WriteArray(parameter1_im_data)
    band.SetNoDataValue(256)

    dataset.FlushCache()
    dataset.BuildOverviews("average", [2, 4, 8, 16, 32, 64])
    del dataset


def predict(predict_loader, model_path, save_path, numclass, show=0, save=0):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = torch.load(model_path)
    net.eval()
    model = net.to(device)
    with torch.no_grad():
        for index, sample in enumerate(predict_loader):
            image = sample["image"].to(device)
            image_path = sample["path"][0]
            im_geotrans, im_proj, im_width, im_height, _ = gettifinfo(image_path)
            output = model(image)

            # 假设 output 是一个元组，我们取第一个元素作为预测结果
            # 请根据您的模型实际返回值进行调整
            logits = output[0]

            # 使用 torch.argmax 获取预测标签
            predicted_labels = torch.argmax(logits, dim=1)

            # 确保 predicted_labels 是二维的
            predicted_labels = predicted_labels.squeeze().cpu().detach().numpy()

            print("Shape of predicted_labels:", predicted_labels.shape)

            # 确保 predicted_labels 是二维数组
            if predicted_labels.ndim != 2:
                # 如果不是二维数组，抛出错误
                raise ValueError(
                    "predicted_labels must be a 2D array, but got shape: {}".format(predicted_labels.shape))

            if show:
                image = image.cpu().detach().numpy().squeeze().transpose(1, 2, 0) * 255
                predicted_labels = predicted_labels.squeeze()
                fig, ax = plt.subplots(1, 2)
                ax[0].imshow(image.astype(np.uint8))
                ax[0].set_title("Original Image")
                ax[1].imshow(predicted_labels.astype(np.uint8))
                ax[1].set_title("Predicted Label")
                plt.close()

            if save:
                numbers = re.findall(r'\d+', image_path.split('/')[-1])
                if numbers:
                    image_number = numbers[0]
                    path = os.path.join(save_path, f"label{image_number}.tif")
                    # 确保传递给 numpy2tif 的是二维数组
                    if predicted_labels.ndim != 2:
                        predicted_labels = predicted_labels.reshape((im_height, im_width))
                    numpy2tif(predicted_labels.astype(np.uint8), path, im_geotrans, im_proj, im_width, im_height, 1)

if __name__ == '__main__':
    transform = transforms.Compose([transforms.ToTensor()])
    # test_image_dir = "D:/Wsy/课题组/张一瑞/UFZ/交付/data/test_pinjie/image5/"
    test_image_dir = "E:/Guotz/BJ_SDTZ/A_CODE/dataset/yx_cut/"
    test_composed = torchvision.transforms.Compose([Stitching_Nptranspose()])
    test_dataset = StitchingDataset(test_image_dir, test_composed)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)
    # SH_Ours

    model_path = "E:/Guotz/BJ_SDTZ/new/model/seg0train_loss=2.0521077013015745test_loss=2.189749060377563cpa=0.5122258558098555_0.021982356261037974_0.04215558946239144_0.021531634506610234.pkl"

    result_path = "E:/Guotz/BJ_SDTZ/new/predict_label/"
    numclass = 8
    predict(test_loader, model_path, result_path, numclass, show=1, save=1)