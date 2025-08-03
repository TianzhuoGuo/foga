import os
import numpy as np
from skimage import io

import torchvision
from torch.utils.data import Dataset,DataLoader

from utils import (Nptranspose,Rotation,H_Mirror,V_Mirror)
# from utils import (RandomCrop,StdCrop)

class TrainDataset(Dataset):
    def __init__(self,image_dir,label_dir,transform=None):

        self.label_dir = label_dir
        self.image_dir = image_dir 
        
        self.data = []
        self.transform = transform

        files = os.listdir(self.image_dir)
        for item in files:
            if item.endswith(".tif"):
                self.data.append(item.split(".tif")[0][5:])
        self.data.sort()

                
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self,index):
 
        image = self.image_dir + "image" + self.data[index] + ".tif"
        label = self.label_dir + "label" + self.data[index]+".tif"

        image = io.imread(image)
        # print("image",image.shape)

        # image = np.reshape(image,(image.shape[0],image.shape[1],1))
        label = io.imread(label) 
        label = np.reshape(label,(label.shape[0],label.shape[1],1))

        image = image.astype(np.float32)
        label = label.astype(np.float32)
        # print(image)
    
        image = image/255.0
        # image = image.clip(min=0,max=1)
        label=label

        sample = {}
        sample["image"] = image
        sample["label"] = label
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample


class TestDataset(Dataset):
    def __init__(self, image_dir, transform=None):

        # self.label_dir = label_dir
        self.image_dir = image_dir

        self.data = []
        self.transform = transform

        files = os.listdir(self.image_dir)
        for item in files:
            if item.endswith(".tif"):
                self.data.append(int(item.split(".tif")[0][5:]))
        self.data.sort()
        print(self.data)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        image = self.image_dir + "image" + str(self.data[index]) + ".tif"
        # label = self.label_dir + "label" + self.data[index]+".tif"

        image = io.imread(image)
        # print("image",image.shape)

        # image = np.reshape(image,(image.shape[0],image.shape[1],1))
        # label = io.imread(label)
        # label = np.reshape(label,(label.shape[0],label.shape[1],1))

        image = image.astype(np.float32)
        # label = label.astype(np.float32)
        # print(image)

        image = image / 255.0
        image = image.clip(min=0, max=1)
        label = label-21.658
        # label = label.clip(min=0,max=1)

        sample = {}
        sample["image"] = image
        # sample["label"] = label

        if self.transform:
            sample = self.transform(sample)

        return sample

class StitchingDataset(Dataset):
    def __init__(self, image_dir, transform=None):

        self.image_dir = image_dir

        self.data = []
        self.transform = transform

        files = os.listdir(self.image_dir)
        for item in files:
            if item.endswith(".tif"):
                self.data.append(item.split(".tif")[0][5:])
        self.data.sort()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):

        image_path = self.image_dir + "image" + str(self.data[index]) + ".tif"

        image = io.imread(image_path)

        image = image.astype(np.float32)
        # print(image)

        image = image / 255.0
        # image = image.clip(min=0,max=1)

        sample = {}
        sample["image"] = image
        sample["path"] = image_path

        if self.transform:
            sample = self.transform(sample)

        return sample
# import h5py
# import numpy as np
# from torch.utils.data import Dataset


# class TrainDataset(Dataset):
#     def __init__(self, h5_file):
#         super(TrainDataset, self).__init__()
#         self.h5_file = h5_file

#     def __getitem__(self, idx):
#         with h5py.File(self.h5_file, 'r') as f:
#             return np.expand_dims(f['lr'][idx] / 255., 0), np.expand_dims(f['hr'][idx] / 255., 0)

#     def __len__(self):
#         with h5py.File(self.h5_file, 'r') as f:
#             return len(f['lr'])


# class EvalDataset(Dataset):
#     def __init__(self, h5_file):
#         super(EvalDataset, self).__init__()
#         self.h5_file = h5_file

#     def __getitem__(self, idx):
#         with h5py.File(self.h5_file, 'r') as f:
#             return np.expand_dims(f['lr'][str(idx)][:, :] / 255., 0), np.expand_dims(f['hr'][str(idx)][:, :] / 255., 0)

#     def __len__(self):
#         with h5py.File(self.h5_file, 'r') as f:
#             return len(f['lr'])
