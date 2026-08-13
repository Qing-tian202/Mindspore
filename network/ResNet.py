# ResNet.py
from mindspore import nn
from mindspore.common.initializer import Normal, HeNormal
import mindspore.ops as ops


class BasicBlock(nn.Cell):
    """ResNet基础块（用于ResNet-18/34）"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()

        # 第一个卷积层
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, pad_mode='pad')
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU()

        # 第二个卷积层
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=1, padding=1, pad_mode='pad')
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 下采样（如果输入输出维度不匹配）
        self.downsample = downsample

    def construct(self, x):
        identity = x

        # 主路径
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        # 残差连接
        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class Bottleneck(nn.Cell):
    """ResNet瓶颈块（用于ResNet-50/101/152）"""
    expansion = 4

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super().__init__()

        # 1x1卷积（降维）
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=1,
                               stride=1, pad_mode='pad')
        self.bn1 = nn.BatchNorm2d(out_channels)

        # 3x3卷积
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                               stride=stride, padding=1, pad_mode='pad')
        self.bn2 = nn.BatchNorm2d(out_channels)

        # 1x1卷积（升维）
        self.conv3 = nn.Conv2d(out_channels, out_channels * 4, kernel_size=1,
                               stride=1, pad_mode='pad')
        self.bn3 = nn.BatchNorm2d(out_channels * 4)

        self.relu = nn.ReLU()
        self.downsample = downsample

    def construct(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out


class ResNet(nn.Cell):
    """ResNet网络主类"""

    def __init__(self, block, layers, num_classes=3, input_channel=3):
        """
        初始化ResNet

        Args:
            block: 基础块类型（BasicBlock 或 Bottleneck）
            layers: 每层块的数量列表 [layer1, layer2, layer3, layer4]
            num_classes: 分类数量
            input_channel: 输入图像通道数
        """
        super().__init__()

        self.in_channels = 64

        # 初始卷积层（适配32x32输入）
        self.conv1 = nn.Conv2d(input_channel, 64, kernel_size=3,
                               stride=1, padding=1, pad_mode='pad')
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU()

        # 对于小图像（32x32），不使用MaxPool2d，因为会丢失太多信息
        # 如果输入图像较大（>64x64），可以取消注释
        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        # ResNet各层
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        # 全局平均池化 + 全连接层
        self.avgpool = nn.AvgPool2d(kernel_size=4)  # 适配32x32输入
        self.flatten = nn.Flatten()
        self.fc = nn.Dense(512 * block.expansion, num_classes, weight_init=Normal(0.02))

    def _make_layer(self, block, out_channels, blocks, stride=1):
        """构建ResNet层"""
        downsample = None

        # 如果维度不匹配，添加下采样
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.SequentialCell([
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                          kernel_size=1, stride=stride, pad_mode='pad'),
                nn.BatchNorm2d(out_channels * block.expansion)
            ])

        # 第一块可能包含下采样
        layers = [block(self.in_channels, out_channels, stride, downsample)]
        self.in_channels = out_channels * block.expansion

        # 剩余块
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.SequentialCell(layers)

    def construct(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # x = self.maxpool(x)  # 如果使用MaxPool2d

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)

        return x


def resnet18(num_classes=3, input_channel=3):
    """ResNet-18"""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes, input_channel)


def resnet34(num_classes=3, input_channel=3):
    """ResNet-34"""
    return ResNet(BasicBlock, [3, 4, 6, 3], num_classes, input_channel)


def resnet50(num_classes=3, input_channel=3):
    """ResNet-50"""
    return ResNet(Bottleneck, [3, 4, 6, 3], num_classes, input_channel)


# 针对COVID-19数据集的轻量级ResNet
class ResNetCovid19(nn.Cell):
    """为COVID-19数据集优化的轻量级ResNet"""

    def __init__(self, num_classes=3, input_channel=3):
        super().__init__()

        # 简化的ResNet结构
        self.conv1 = nn.Conv2d(input_channel, 32, kernel_size=3, stride=1, padding=1, pad_mode='pad')
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU()

        # 残差块
        self.block1 = self._make_basic_block(32, 32)
        self.block2 = self._make_basic_block(32, 64, stride=2)
        self.block3 = self._make_basic_block(64, 128, stride=2)
        self.block4 = self._make_basic_block(128, 256, stride=2)

        # 全局池化 + 全连接
        self.avgpool = nn.AvgPool2d(kernel_size=4)
        self.flatten = nn.Flatten()
        self.fc = nn.Dense(256, num_classes)

    def _make_basic_block(self, in_channels, out_channels, stride=1):
        """构建基础残差块"""
        return nn.SequentialCell([
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride,
                      padding=1, pad_mode='pad'),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1,
                      padding=1, pad_mode='pad'),
            nn.BatchNorm2d(out_channels)
        ])

    def construct(self, x):
        # 初始卷积
        x = self.conv1(x)
        x = self.bn1(x)
        identity = x
        x = self.relu(x)

        # block1 (stride=1, 通道不变)
        block1_out = self.block1(x)
        x = identity + block1_out  # 使用保存的identity
        x = self.relu(x)

        # block2 (stride=2)
        identity = x
        block2_out = self.block2(x)
        # 对identity进行下采样
        identity = nn.Conv2d(32, 64, kernel_size=1, stride=2, padding=0, pad_mode='pad')(identity)
        identity = nn.BatchNorm2d(64)(identity)
        x = identity + block2_out
        x = self.relu(x)

        # block3 (stride=2)
        identity = x
        block3_out = self.block3(x)
        identity = nn.Conv2d(64, 128, kernel_size=1, stride=2, padding=0, pad_mode='pad')(identity)
        identity = nn.BatchNorm2d(128)(identity)
        x = identity + block3_out
        x = self.relu(x)

        # block4 (stride=2)
        identity = x
        block4_out = self.block4(x)
        identity = nn.Conv2d(128, 256, kernel_size=1, stride=2, padding=0, pad_mode='pad')(identity)
        identity = nn.BatchNorm2d(256)(identity)
        x = identity + block4_out
        x = self.relu(x)

        x = self.avgpool(x)
        x = self.flatten(x)
        x = self.fc(x)

        return x


# # 使用示例
# if __name__ == "__main__":
#     import mindspore
#     import numpy as np
#
#     # 测试模型
#     mindspore.set_context(mode=mindspore.PYNATIVE_MODE, device_target="CPU")
#
#     # 创建不同版本的ResNet
#     models = {
#         'ResNet-18': resnet18,
#         'ResNet-34': resnet34,
#         'ResNet-50': resnet50,
#         'ResNet-Covid19': ResNetCovid19
#     }
#
#     for name, model_func in models.items():
#         if name == 'ResNet-Covid19':
#             model = model_func()
#         else:
#             model = model_func(num_classes=3, input_channel=3)
#
#         # 测试前向传播
#         test_input = mindspore.Tensor(np.random.randn(2, 3, 32, 32).astype(np.float32))
#         output = model(test_input)
#         print(f"{name} 输出形状: {output.shape}")
#
#         # 打印参数量
#         total_params = sum(p.size for p in model.trainable_params())
#         print(f"{name} 参数量: {total_params:,}")
#         print("-" * 40)