import os
from mindspore import nn, dataset as ds
import numpy as np
from tools import DATA_DIR
from PIL import Image


class Covid19Dataset:
    """COVID-19数据集加载类"""

    def __init__(self, data_path = f"{DATA_DIR}/covid19-image-dataset/Covid19-dataset"):
        self.data_path = data_path
        self.classes = ['Covid', 'Normal', 'Viral Pneumonia']
        self.class_to_idx = {cls: i for i, cls in enumerate(self.classes)}
        self.image_paths = []
        self.labels = []

        # 加载训练集和测试集路径
        self._load_data()

    def _load_data(self):
        """加载所有图片路径和标签"""
        for split in ['train', 'test']:
            split_path = os.path.join(self.data_path, split)
            if not os.path.exists(split_path):
                continue

            for class_name in self.classes:
                class_path = os.path.join(split_path, class_name)
                if not os.path.exists(class_path):
                    continue

                # 获取该类别下所有图片
                for img_name in os.listdir(class_path):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        img_path = os.path.join(class_path, img_name)
                        self.image_paths.append((img_path, self.class_to_idx[class_name], split))

        print(f"总共加载 {len(self.image_paths)} 张图片")
        print(f"训练集: {sum(1 for _, _, split in self.image_paths if split == 'train')} 张")
        print(f"测试集: {sum(1 for _, _, split in self.image_paths if split == 'test')} 张")


def create_dataset(data_path, batch_size=32, image_size=(32, 32)):
    """创建MindSpore数据集"""

    # 创建数据集对象
    dataset = Covid19Dataset(data_path)

    # 准备数据
    images_train = []
    labels_train = []

    images_test = []
    labels_test = []

    for img_path, label, split in dataset.image_paths:
        if split == 'train':
            # 读取图片
            img = Image.open(img_path)

            # 转换为RGB（处理灰度图）
            if img.mode != 'RGB':
                img = img.convert('RGB')

            # 调整大小
            img = img.resize(image_size)

            # 转换为numpy数组并归一化
            img_array = np.array(img).astype(np.float32) / 255.0
            # 转换为CHW格式 (C, H, W)
            img_array = np.transpose(img_array, (2, 0, 1))

            images_train.append(img_array)
            labels_train.append(label)
        else:
            # 读取图片
            img = Image.open(img_path)

            # 转换为RGB（处理灰度图）
            if img.mode != 'RGB':
                img = img.convert('RGB')

            # 调整大小
            img = img.resize(image_size)

            # 转换为numpy数组并归一化
            img_array = np.array(img).astype(np.float32) / 255.0
            # 转换为CHW格式 (C, H, W)
            img_array = np.transpose(img_array, (2, 0, 1))

            images_test.append(img_array)
            labels_test.append(label)

    # print(images)
    # print(f"{len(labels)}, \n {labels}")
    # 转换为Tensor
    images_train = np.array(images_train)
    labels_train = np.array(labels_train)

    images_test = np.array(images_train)
    labels_test = np.array(labels_train)

    # 创建MindSpore数据集
    train_dataset = ds.NumpySlicesDataset({
        "image": images_train,
        "label": labels_train
    })

    test_dataset = ds.NumpySlicesDataset({
        "image": images_test,
        "label": labels_test
    })


    train_dataset = train_dataset.batch(batch_size, drop_remainder=False)
    test_dataset = test_dataset.batch(batch_size, drop_remainder=False)

    return train_dataset, test_dataset