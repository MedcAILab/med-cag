import torch
import torch.nn as nn

#18/34
class BasicBlock_2d(nn.Module):
    expansion = 1 #每一个conv的卷积核个数的倍数

    def __init__(self, in_channel, out_channel, stride=1, downsample=None):#downsample对应虚线残差结构
        super(BasicBlock_2d, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channel)#BN处理
        self.relu = nn.ReLU(inplace=True) # 尽量使用inplace操作flag，节省显存
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channel)
        self.downsample = downsample

    def forward(self, x):
        identity = x #捷径上的输出值，为了保证原始输入与卷积后的输出层叠加时维度相同
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += identity
        out = self.relu(out)

        return out

#50,101,152
class Bottleneck_2d(nn.Module):
    '''

    :param in_channel: 输入block的之前的通道数
    :param out_channel: 在block中间处理的时候的通道数
            out_channel*self.extention:输出的维度
    :param stride:卷积步长
    :param downsample:在_make_layer函数中赋值，在resnet每层链接的第一个卷积层需要改变通道 如resnet50 conv2_x输出的256降低为128 conv3_x的输入
    '''
    expansion = 4 #4倍，类变量，可通过类名修改

    def __init__(self, in_channel, out_channel, stride=1, downsample=None):
        super(Bottleneck_2d, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=in_channel, out_channels=out_channel,
                               kernel_size=1, stride=1, bias=False)  # squeeze channels
        self.bn1 = nn.BatchNorm2d(out_channel)
        # -----------------------------------------
        self.conv2 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel,
                               kernel_size=3, stride=stride, bias=False, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channel)
        # -----------------------------------------
        self.conv3 = nn.Conv2d(in_channels=out_channel, out_channels=out_channel*self.expansion,#输出*4
                               kernel_size=1, stride=1, bias=False)  # unsqueeze channels
        self.bn3 = nn.BatchNorm2d(out_channel*self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        if self.downsample is not None:
            identity = self.downsample(x)

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        out += identity  # 残差连接
        out = self.relu(out)

        return out


class ResNet2d(nn.Module):
    """
    __init__
        block: 堆叠的基本模块
        block_num: 基本模块堆叠个数,是一个list,对于resnet50=[3,4,6,3]
        num_classes: 全连接之后的分类特征维度

    _make_layer
        block: 堆叠的基本模块
        channel: 每个stage中堆叠模块的第一个卷积的卷积核个数，对resnet50分别是:64,128,256,512
        block_num: 当期stage堆叠block个数
        stride: 默认卷积步长
    """

    def __init__(self, block, blocks_num, num_classes=1000, include_top=True):  # block残差结构 include_top为了之后搭建更加复杂的网络
        super(ResNet2d, self).__init__()
        self.include_top = include_top
        self.in_channel = 64  # conv1的输出维度

        self.conv1_2d = nn.Conv2d(3, self.in_channel, kernel_size=7, stride=2,
                                  padding=3, bias=False)
        self.bn1_2d = nn.BatchNorm2d(self.in_channel)
        self.relu_2d = nn.ReLU(inplace=True)
        self.maxpool_2d = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)  # H/2,W/2。C不变
        self.layer1_2d = self._make_layer(block, 64, blocks_num[0])  # H,W不变。downsample控制的shortcut，out_channel=64x4=256
        self.layer2_2d = self._make_layer(block, 128, blocks_num[1],
                                          stride=2)  # H/2, W/2。downsample控制的shortcut，out_channel=128x4=512
        self.layer3_2d = self._make_layer(block, 256, blocks_num[2],
                                          stride=2)  # H/2, W/2。downsample控制的shortcut，out_channel=256x4=1024
        self.layer4_2d = self._make_layer(block, 512, blocks_num[3],
                                          stride=2)  # H/2, W/2。downsample控制的shortcut，out_channel=512x4=2048
        if self.include_top:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))  # output size = (1, 1)自适应
            self.fc = nn.Linear(512 * block.expansion, num_classes)

        for m in self.modules():  # 权重初始化
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, channel, block_num, stride=1):
        """
        第一个输入参数 block 选择要使用的模块是 BasicBlock 还是 Bottleneck 类，
        第二个输入参数 channel 是该模块的输出通道数，
        第三个输入参数 block_num 是每个 blocks 中包含多少个 residual 子结构。
        """
        downsample = None  # 用于控制shorcut路的
        if stride != 1 or self.in_channel != channel * block.expansion:
            # 对resnet50：conv2中特征图尺寸H,W不需要下采样/2，但是通道数x4，
            # 因此shortcut通道数也需要x4。对其余conv3,4,5，既要特征图尺寸H,W/2，又要shortcut维度x4
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channel, channel * block.expansion, kernel_size=1, stride=stride, bias=False),
                # out_channels决定输出通道数x4，stride决定特征图尺寸H,W/2
                nn.BatchNorm2d(channel * block.expansion))

        layers = []
        layers.append(block(self.in_channel, channel, downsample=downsample,
                            stride=stride))  # 定义convi_x中的第一个残差块，只有第一个需要设置downsample和stride
        self.in_channel = channel * block.expansion  # 在下一次调用_make_layer函数的时候，self.in_channel已经x4

        for _ in range(1, block_num):  # 通过循环堆叠其余残差块(堆叠了剩余的block_num-1个)
            layers.append(block(self.in_channel, channel))

        return nn.Sequential(*layers)  # '*'的作用是将list转换为非关键字参数传入

    def forward(self, x):
        x = self.conv1_2d(x)
        x = self.bn1_2d(x)
        x = self.relu_2d(x)
        x = self.maxpool_2d(x)

        x = self.layer1_2d(x)
        x = self.layer2_2d(x)
        x = self.layer3_2d(x)
        x = self.layer4_2d(x)

        if self.include_top:
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            x = self.fc(x)

        return x

def generate_model(model_depth=50, n_classes=1, include_top=True):
    assert model_depth in [10, 18, 34, 50, 101, 152, 200]
    if model_depth == 10:
        model = ResNet2d(BasicBlock_2d, [1, 1, 1, 1], num_classes=n_classes, include_top=include_top)
    elif model_depth == 18:
        model = ResNet2d(BasicBlock_2d, [2, 2, 2, 2], num_classes=n_classes, include_top=include_top)
    elif model_depth == 34:
        model = ResNet2d(BasicBlock_2d, [3, 4, 6, 3], num_classes=n_classes, include_top=include_top)
    elif model_depth == 50:
        model = ResNet2d(Bottleneck_2d, [3, 4, 6, 3], num_classes=n_classes, include_top=include_top)
    elif model_depth == 101:
        model = ResNet2d(Bottleneck_2d, [3, 4, 23, 3], num_classes=n_classes, include_top=include_top)
    elif model_depth == 152:
        model = ResNet2d(Bottleneck_2d, [3, 8, 36, 3], num_classes=n_classes, include_top=include_top)
    elif model_depth == 200:
        model = ResNet2d(Bottleneck_2d, [3, 24, 36, 3], num_classes=n_classes, include_top=include_top)
    return model

if __name__ == '__main__':
    input = torch.randn([4,3,512,512])
    model = generate_model(model_depth=50, n_classes=1)
    output = model(input)
    print(output.shape)