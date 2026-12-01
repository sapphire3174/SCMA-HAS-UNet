import torch
import cv2
import os
import glob
from torch.utils.data import Dataset
import random


class ISBI_Loader(Dataset):
    def __init__(self, data_path, augment=True):
        self.data_path = data_path
        self.augment = augment
        self.imgs_path = glob.glob(os.path.join(data_path, 'Training_Images/*.png'))

    def augment(self, image, label):
        # Apply random rotation
        angle = random.uniform(-15, 15)
        M = cv2.getRotationMatrix2D((image.shape[1] / 2, image.shape[0] / 2), angle, 1)
        image = cv2.warpAffine(image, M, (image.shape[1], image.shape[0]))
        label = cv2.warpAffine(label, M, (label.shape[1], label.shape[0]), flags=cv2.INTER_NEAREST)

        # Apply random flipping
        flipCode = random.choice([-1, 0, 1, 2])
        if flipCode != 2:
            image = cv2.flip(image, flipCode)
            label = cv2.flip(label, flipCode)

        # Random brightness/contrast adjustment
        if random.random() > 0.5:
            alpha = random.uniform(0.8, 1.2)  # Simple contrast control
            beta = random.uniform(-10, 10)  # Simple brightness control
            image = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)

        return image, label

    def __getitem__(self, index):
        image_path = self.imgs_path[index]
        label_path = image_path.replace('Training_Images', 'Training_Labels')
        # label_path = label_path.replace('.jpg', '.png')  # todo 更新标签文件的逻辑

        image = cv2.imread(image_path)
        label = cv2.imread(label_path)
        image = cv2.resize(image, (512, 512))
        label = cv2.resize(label, (512, 512), interpolation=cv2.INTER_NEAREST)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        label = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)

        if label.max() > 1:
            label = label / 255

        # Apply data augmentation
        if self.augment:
            image, label = self.augment(image, label)

        image = image.reshape(1, image.shape[0], image.shape[1])
        label = label.reshape(1, label.shape[0], label.shape[1])
        return image, label

    def __len__(self):
        return len(self.imgs_path)


class ISBI_Loader_val(Dataset):
    def __init__(self, data_path):
        self.data_path = data_path
        self.imgs_path = glob.glob(os.path.join(data_path, 'Val_Images/*.png'))

    def __getitem__(self, index):
        image_path = self.imgs_path[index]
        label_path = image_path.replace('Val_Images', 'Val_Labels')
        # label_path = label_path.replace('.jpg', '.png') # todo 更新标签文件的逻辑

        image = cv2.imread(image_path)
        label = cv2.imread(label_path)
        image = cv2.resize(image, (512, 512))
        label = cv2.resize(label, (512, 512), interpolation=cv2.INTER_NEAREST)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        label = cv2.cvtColor(label, cv2.COLOR_BGR2GRAY)

        if label.max() > 1:
            label = label / 255

        image = image.reshape(1, image.shape[0], image.shape[1])
        label = label.reshape(1, label.shape[0], label.shape[1])
        return image, label

    def __len__(self):
        return len(self.imgs_path)

    
if __name__ == "__main__":
    isbi_dataset = ISBI_Loader("data/train/")
    print("数据个数：", len(isbi_dataset))
    train_loader = torch.utils.data.DataLoader(dataset=isbi_dataset,
                                               batch_size=2, 
                                               shuffle=True)
    for image, label in train_loader:
        print(image.shape)