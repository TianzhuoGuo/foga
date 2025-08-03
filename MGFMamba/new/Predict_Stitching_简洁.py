import os
import torchvision
from torch.utils.data import Dataset, DataLoader, random_split
from torchvision import transforms
import random
# from tqdm import trange #gtz
import datetime
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from acc_ass import SegmentationMetric, Evalue
import matplotlib.pyplot as plt
from datasets import TrainDataset,TestDataset,StitchingDataset
from utils import (Nptranspose,Stitching_Nptranspose,Rotation,H_Mirror,V_Mirror) #Stitching_Nptranspose是用于最后拼接大图的
from skimage import io #gtz
# import gdal
from osgeo import gdal
import re


def gettifinfo(tifpath):
    tifpath = tifpath
    ds = gdal.Open(tifpath)
    im_data = ds.ReadAsArray()
    im_geotrans = ds.GetGeoTransform()
    im_proj = ds.GetProjection()
    im_width = ds.RasterXSize  # Õ¤¸ñ¾ØÕóµÄÁÐÊý
    im_height = ds.RasterYSize
    return im_geotrans, im_proj, im_width, im_height, im_data

# def numpy2tif(parameter1_im_data, path, im_geotrans, im_proj, im_width, im_height):
#     # 确保路径中的目录存在
#     os.makedirs(os.path.dirname(path), exist_ok=True)
#     driver = gdal.GetDriverByName("GTiff")
#     dataset = driver.Create(path, im_width, im_height, 1, gdal.GDT_Float32, options=["INTERLEAVE=PIXEL"])
#     # 如果无法创建文件，提早终止函数
#     if dataset is None:
#         raise FileNotFoundError(f"无法创建文件：{path}")
#
#     dataset.SetGeoTransform(im_geotrans)
#     dataset.SetProjection(im_proj)
#     band = dataset.GetRasterBand(1)
#     band.WriteArray(parameter1_im_data)
#     nodata = parameter1_im_data[0][0]
#     band.SetNoDataValue(256)
#     dataset.FlushCache()
#     for i in range(1, 2):
#         band = dataset.GetRasterBand(i)
#     dataset.BuildOverviews("average", [2, 4, 8, 16, 32, 64])
#     del dataset


###可以保存全部通道
def numpy2tif(parameter1_im_data, path, im_geotrans, im_proj, im_width, im_height, num_bands):
    # 确保路径中的目录存在
    os.makedirs(os.path.dirname(path), exist_ok=True)
    driver = gdal.GetDriverByName("GTiff")
    dataset = driver.Create(path, im_width, im_height, num_bands, gdal.GDT_Float32, options=["INTERLEAVE=BAND"])
    if dataset is None:
        raise FileNotFoundError(f"无法创建文件：{path}")

    dataset.SetGeoTransform(im_geotrans)
    dataset.SetProjection(im_proj)
    for i in range(num_bands):
        band = dataset.GetRasterBand(i + 1)
        # print(parameter1_im_data[i].shape)

        band.WriteArray(parameter1_im_data[i])
        band.SetNoDataValue(256)
    dataset.FlushCache()
    dataset.BuildOverviews("average", [2, 4, 8, 16, 32, 64])
    del dataset

def predict(predict_loader, model_path, save_path, numclass, show=0, save=0):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(device)
    net = torch.load(model_path)
    net.eval()
    model = net.to(device)
    with torch.no_grad():
        allhist = np.zeros((numclass, numclass))
        for index, sample in enumerate(predict_loader):
            image = sample["image"]
            image = image.to(torch.float32)  # torch.float32
            image = image.to(device)

#            label = sample["label"] #t
#            label = label.long()  #t
            image_path = sample["path"][0]
            # print(image_path)

            im_geotrans, im_proj, im_width, im_height, _ = gettifinfo(image_path)

            image = image.to(device)
#            label = label.to(device) #t
            output,out_feature= model(image) #Ours
            # print("out_feature=",out_feature.shape)
            # output = model(image)
            _, output = torch.max(output, dim=1)


#            label = label.cpu().detach().numpy() #t
            image = image.cpu().detach().numpy()
            output = output.cpu().detach().numpy()
            out_feature = out_feature.cpu().detach().numpy()


            if show:
                image = image.squeeze().transpose(1, 2, 0) * 255
                output = output.squeeze()
#                label = label.squeeze()  #t

                fig, ax = plt.subplots(2, 2)
                ax[0, 0].imshow(image.astype(np.uint8))

                ax[0, 1].imshow(output.astype(np.uint8))
#                ax[1, 0].imshow(label.astype(np.uint8))#t
                ax[1, 1].imshow(image.astype(np.uint8))
                ax[0, 0].set_title("origion_image")
                ax[0, 1].set_title("pred_label")
                ax[1, 0].set_title("real_label")
                ax[1, 1].set_title("Input")
                ax[0, 0].xaxis.set_ticks([])
                ax[0, 0].yaxis.set_ticks([])
                ax[0, 1].xaxis.set_ticks([])
                ax[0, 1].yaxis.set_ticks([])
                ax[1, 0].xaxis.set_ticks([])
                ax[1, 0].yaxis.set_ticks([])
                ax[1, 1].xaxis.set_ticks([])
                ax[1, 1].yaxis.set_ticks([])
                # plt.savefig(save_path + "/" + str(index) + ".png")
                # plt.show()
                plt.close()


            if save:
                pred_image = image.copy()
                # print(pred_image.shape)
                # 提取文件名中的数字
                numbers = re.findall(r'\d+', image_path.split('/')[-1])
                if numbers:
                    image_number = numbers[0]  # 提取到的第一个数字序列
                    print(image_number)
                    # 构建新的文件路径
                    path = result_path + "label" + image_number + ".tif"
                # numpy2tif(output.astype(np.uint8), path, im_geotrans, im_proj, im_width, im_height,1)
                # numpy2tif(out_feature.astype(np.uint8), path, im_geotrans, im_proj, im_width, im_height)
                numpy2tif(out_feature.squeeze(0), path, im_geotrans, im_proj, im_width, im_height, out_feature.shape[1])




if __name__ == '__main__':
    transform = transforms.Compose([transforms.ToTensor()])

    test_image_dir = "E:/Guotz/BJ4h_SDTZ/A_CODE/dataset/yx_cut/"
    test_composed = torchvision.transforms.Compose([Stitching_Nptranspose()])
    test_dataset = StitchingDataset(test_image_dir, test_composed)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=8, pin_memory=True)
    #SH_Ours


    model_path = "E:/Guotz/BJ4h_SDTZ/new/model/seg0train_loss=2.0521077013015745test_loss=2.189749060377563cpa=0.5122258558098555_0.021982356261037974_0.04215558946239144_0.021531634506610234.pkl"

    result_path = "E:/Guotz/BJ4h_SDTZ/new/predict/"
    numclass = 8
    predict(test_loader, model_path, result_path, numclass, show=1, save=1)

