from network import LeNet,resnet18,resnet34,resnet50,ResNetCovid19
from tools import DATA_DIR,BASE_DIR
from pre_process import create_dataset
from training import train_covid,evaluate_covid
from mindspore import nn
from mindspore import ops
import mindspore
from PIL import Image
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
import numpy as np

class Covid19_Model:
    def __init__(self,model_type = 'LeNet',num_classes=3, input_channel=3, learning_rate=0.001):
        """
        初始化模型

        Args:
            num_classes: 分类数量
            input_channel: 输入图像的通道数
            learning_rate: 学习率
            model_type: 模型类型 ('LeNet', 'resnet18', 'resnet34', 'resnet50', 'ResNetCovid19')
            data_path: 数据集路径
        """
        self.num_classes = num_classes
        self.input_channel = input_channel
        self.model_type = model_type

        # 数据路径
        self.data_path =  f"{DATA_DIR}/covid19-image-dataset/Covid19-dataset"

        # 创建模型
        self.model = self.setup_model()

        # 损失函数
        self.loss_fn = nn.CrossEntropyLoss()

        # 优化器
        self.optimizer = nn.Adam(self.model.trainable_params(), learning_rate=learning_rate)

        self.train_dataset, self.test_dataset = [], []
        self.setup_data()

    def setup_data(self):
        # 创建数据集
        self.train_dataset, self.test_dataset = create_dataset(self.data_path, batch_size=32)

    def setup_model(self):
        if self.model_type == 'LeNet':
            return LeNet(num_classes=self.num_classes, input_channel=self.input_channel)
        elif self.model_type == 'resnet18':
            return resnet18(self.num_classes, self.input_channel)
        elif self.model_type == 'resnet34':
            return resnet34(self.num_classes, self.input_channel)
        elif self.model_type == 'resnet50':
            return resnet50(self.num_classes, self.input_channel)
        elif self.model_type == 'ResNetCovid19':
            return ResNetCovid19(self.num_classes, self.input_channel)
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")


    def train_model(self):
        # 训练
        print("开始训练...")

        best_acc = 0.0

        history = train_covid(
            model=self.model,
            train_dataset=self.train_dataset,
            loss_fn=self.loss_fn,
            optimizer=self.optimizer,
            epochs=20
        )

        # 验证
        if self.test_dataset is not None:
            accuracy = evaluate_covid(self.model, self.test_dataset)
            history['val_acc'].append(accuracy)
            print(f"验证准确率: {accuracy:.4f}")

            # 保存最佳模型
            if accuracy > best_acc:
                best_acc = accuracy
                self.save_model()
                print(f"保存最佳模型 (准确率: {best_acc:.4f})")

        print("\n训练完成！")
        print(f"最佳验证准确率: {max(history['val_acc']):.4f}")

    def predict_image(self,image_path, class_names=['Covid', 'Normal', 'Viral Pneumonia']):
        """预测单张图片"""
        # 加载并预处理图片
        img = Image.open(image_path).convert('RGB')
        img = img.resize((32, 32))
        img_array = np.array(img).astype(np.float32) / 255.0
        img_array = np.transpose(img_array, (2, 0, 1))
        img_tensor = mindspore.Tensor(np.expand_dims(img_array, axis=0))

        # 预测
        self.model.set_train(False)
        output = self.model(img_tensor)
        pred = ops.argmax(output,dim=1).asnumpy()[0]
        confidence = ops.softmax(output).asnumpy()[0]

        return class_names[pred], confidence[pred]

    def save_model(self):
        mindspore.save_checkpoint(self.model, f"{BASE_DIR}/model_prama/covid19_{self.model_type}_best_model.ckpt")

    def load_model(self):
        # Instantiate a random initialized model
        self.model = self.setup_model()
        # Load checkpoint and load parameter to model
        param_dict = mindspore.load_checkpoint(f"{BASE_DIR}/model_prama/covid19_{self.model_type}_best_model.ckpt")
        param_not_load, _ = mindspore.load_param_into_net(self.model, param_dict)
        print(f"未加载参数列表：{param_not_load}")

    def evaluate_confusion_matrix(self,class_names=['Covid', 'Normal', 'Viral Pneumonia']):
        """计算混淆矩阵"""
        """配置matplotlib支持中文显示"""
        # 设置字体为支持中文的字体
        plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

        self.model.set_train(False)
        all_preds = []
        all_labels = []

        for data, label in self.test_dataset.create_tuple_iterator():
            output = self.model(data)
            pred = ops.argmax(output,dim=1).asnumpy()
            all_preds.extend(pred)
            all_labels.extend(label.asnumpy())

        cm = confusion_matrix(all_labels, all_preds)

        # 可视化混淆矩阵
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=class_names, yticklabels=class_names)
        plt.title('混淆矩阵')
        plt.xlabel('预测类别')
        plt.ylabel('真实类别')
        plt.show()

        return cm