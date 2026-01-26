import time
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from torchvision.datasets import CIFAR10, CIFAR100
from functools import partial
from tqdm import tqdm
from torch.cuda.amp import autocast
from torch.cuda.amp import GradScaler as GradScaler


class Cutout(object):  # 数据增强手段，从原图上掩一些块
    def __init__(self, n_holes, length):
        self.n_holes = n_holes  # 被从原图上切除的块的数量
        self.length = length  # 被切除块的边长

    def __call__(self, img):  # img数据类型(C, H, W)，颜色通道、高、宽
        h, w = img.size(1), img.size(2)
        mask = np.ones((h, w), np.float32)
        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)
            mask[y1: y2, x1: x2] = 0.
        pass
        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask
        return img


def cifar10(cutout=True, download=True):
    aug = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()]
    if cutout:
        aug.append(Cutout(n_holes=1, length=16))
    transform_train = transforms.Compose(aug)
    transform_test = transforms.Compose([transforms.ToTensor(), ])
    train_dataset = CIFAR10(root='~/Dataset/CiFar/10', train=True, download=download, transform=transform_train)
    val_dataset = CIFAR10(root='~/Dataset/CiFar/10', train=False, download=download, transform=transform_test)
    norm = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    return train_dataset, val_dataset, norm


def cifar100(cutout=True, download=True):
    aug = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()]
    if cutout:
        aug.append(Cutout(n_holes=1, length=16))
    transform_train = transforms.Compose(aug)
    transform_test = transforms.Compose([transforms.ToTensor(), ])
    train_dataset = CIFAR100(root='~/Dataset/CiFar/100', train=True, download=download, transform=transform_train)
    val_dataset = CIFAR100(root='~/Dataset/CiFar/100', train=False, download=download, transform=transform_test)
    norm = ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    return train_dataset, val_dataset, norm


# 深度学习网络结构部分
class TensorNormalization(nn.Module):
    def __init__(self, mean, std):
        super(TensorNormalization, self).__init__()
        if not isinstance(mean, torch.Tensor):
            mean = torch.tensor(mean)
        if not isinstance(std, torch.Tensor):
            std = torch.tensor(std)
        self.mean = mean
        self.std = std

    def forward(self, X):
        return normalizex(X, self.mean, self.std)

    def extra_repr(self) -> str:
        return 'mean=%s, std=%s' % (self.mean, self.std)


def normalizex(tensor, mean, std):
    mean = mean[None, :, None, None]
    std = std[None, :, None, None]
    if mean.device != tensor.device:
        mean = mean.to(tensor.device)
        std = std.to(tensor.device)
    return tensor.sub(mean).div(std)


def plt_fmaps(in_data, out_name):
    in_data = in_data.to('cpu')
    array = in_data.detach().numpy()
    plt.figure(figsize=(8, 6))
    plt.imshow(array)
    plt.colorbar()
    plt.title(' ')
    plt.axis('off')
    plt.savefig(out_name, bbox_inches='tight', pad_inches=0.1, dpi=150)
    plt.close()


def plt_curves(data_file, label_name, figure_loc):
    val_acc = torch.tensor(torch.load(data_file, map_location=torch.device('cpu')))

    plt.figure(figsize=(20, 10), dpi=100)
    x = numpy.arrange(val_acc.size()[0])
    plt.plot(x, val_acc, linewidth=5, label=label_name)
    plt.legend()
    plt.savefig(figure_loc + str(".eps"), format='eps')
    plt.savefig(figure_loc + str(".png"), format='png')
    plt.show()


def add_dimention(x, T):
    x.unsqueeze_(1)
    x = x.repeat(T, 1, 1, 1, 1)
    return x


class Synapse_and_dendritic_layer(nn.Module):  # AND
    def __init__(self, in_plane, out_plane, kernel_size, stride, padding, bias=True):
        super(Synapse_and_dendritic_layer, self).__init__()
        self.syn_wt = nn.Conv2d(in_plane, out_plane, kernel_size=(1, 1), stride=(1, 1), padding=0)
        self.syn_sig = nn.Sigmoid()  # 突触激活操作
        self.den = nn.Conv2d(
            out_plane, out_plane, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias, padding_mode="replicate")  # 树突操作
        nn.init.constant_(self.den.weight, val=0)
        for i in range(self.den.weight.shape[0]):
            nn.init.constant_(self.den.weight[i, i], val=1)
        for param in self.den.parameters():
            param.requires_grad = False
        self.bn = nn.BatchNorm2d(out_plane)

    def forward(self, x):
        out = self.syn_wt(x)  # 突触加权操作
        out = self.syn_sig(out) + 1e-8  # 突触激活操作
        out = torch.exp(self.den(torch.log(out)))  # 树突的连乘
        out = self.bn(out)
        return out


class Membrance_layer(nn.Module):  # OR
    def __init__(self, brN: int):
        super().__init__()
        self.N = brN

    def forward(self, x: torch.Tensor):
        bs_T, ch, len = x.size()[0], x.size()[1], x.size()[2]
        ch_new = ch // self.N
        out = torch.reshape(x, (bs_T, ch_new, self.N, len, len))
        out = torch.sum(out, dim=2)
        return out


class ResidualBlock(nn.Module):
    def __init__(self, in_ch, out_ch, neuron_module, brN, stride=1, shortcut=None):
        super(ResidualBlock, self).__init__()
        self.in_ch, self.out_ch, self.stride = in_ch, out_ch, stride
        self.brN = brN

        self.conv1 = conv(in_ch, int(out_ch/2), 3, stride, 1, bias=False)
        self.sad1 = Synapse_and_dendritic_layer(in_ch, int(out_ch/2), 3, stride, 1, bias=False)
        self.mem1 = Membrance_layer(brN)
        self.neuron1 = neuron_module()
        self.conv2 = conv(out_ch, out_ch, 3, 1, 1, bias=False)
        #self.sad2 = Synapse_and_dendritic_layer(int(out_ch/brN), int(out_ch*brN), 3, 1, 1, bias=False)
        #self.mem2 = Membrance_layer(brN)
        self.neuron2 = neuron_module()

        self.right = shortcut

    def forward(self, input):
        #print("Input shape: " + str(input.shape))
        ###plt_fmaps(input[0, 0], "block_inputs0_0.png")
        out_conv = self.conv1(input)
        out_den = self.sad1(input)
        ###plt_fmaps(out_den[0, 0], "block_out_den_m0.png")
        out_den = self.mem1(out_den)
        ###plt_fmaps(out_conv[0, 0], "block_out_conv0_0.png")
        ###plt_fmaps(out_den[0, 0], "block_out_den0_0.png")
        #print("out_conv shape: " + str(out_conv.shape))
        #print("out_den shape: " + str(out_den.shape))
        out = torch.cat((out_conv, out_den), dim=1)
        #print("out shape: " + str(out.shape))
        out = self.neuron1(out)

        out = self.conv2(out)
        #out = self.sad2(out)
        #out = self.mem2(out)
        residual = input if self.right is None else self.right(input)
        out += residual
        out = self.neuron2(out)
        return out


class conv(nn.Module):
    def __init__(self, in_plane, out_plane, kernel_size, stride, padding, bias=True):
        super(conv, self).__init__()
        self.fwd = nn.Sequential(nn.Conv2d(
            in_plane, out_plane, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias),
            nn.BatchNorm2d(out_plane))

    def forward(self, x):
        x = self.fwd(x)
        return x


class ResNet(nn.Module):
    def __init__(self, resnet_name, T, dt, num_classes,
                 neuron_module, norm=None,
                 init_c=3, in_h=32, in_w=32, input_type='img'):
        super(ResNet, self).__init__()
        self.resnet_name = resnet_name
        self.neuron_module = neuron_module
        self.T = T
        self.dt = dt
        self.input_type = input_type
        self.brN = 1 # 2 4
        if init_c == 3:
            if norm is not None and isinstance(norm, tuple):
                self.norm = TensorNormalization(*norm)
            else:
                self.norm = TensorNormalization((0, 0, 0), (1, 1, 1))
        elif init_c == 1:  # mnist
            self.norm = TensorNormalization(0, 1)
        _cfg = [[128, 128, 3, 1], [128, 256, 3, 2], [256, 512, 2, 2], []]
        self.pre_conv = conv(init_c, _cfg[0][0], 3, stride=1, padding=1, bias=False)
        #self.layer0_SAD = Synapse_and_dendritic_layer(
        #    in_plane=init_c, out_plane=_cfg[0][0], kernel_size=3, stride=1, padding=1, bias=False)
        #self.layer0_M = Membrance_layer(self.brN)
        self.neuron0 = neuron_module()
        p = 1
        out_c = 0
        if len(_cfg[0]) > 0: 
        #int(_cfg[0][0]/self.brN)
            self.layer1 = self.make_layer(_cfg[0][0], _cfg[0][0], _cfg[0][2], stride=_cfg[0][3])
            p *= _cfg[0][3]
            out_c = _cfg[0][1]
        else:
            self.layer1 = nn.Sequential()
        if len(_cfg[1]) > 0:
            self.layer2 = self.make_layer(_cfg[1][0], _cfg[1][1], _cfg[1][2], stride=_cfg[1][3])
            p *= _cfg[1][3]
            out_c = _cfg[1][1]
        else:
            self.layer2 = nn.Sequential()
        if len(_cfg[2]) > 0:
            self.layer3 = self.make_layer(_cfg[2][0], _cfg[2][1], _cfg[2][2], stride=_cfg[2][3])
            p *= _cfg[2][3]
            out_c = _cfg[2][1]
        else:
            self.layer3 = nn.Sequential()
        if len(_cfg[3]) > 0:
            self.layer4 = self.make_layer(_cfg[3][0], _cfg[3][1], _cfg[3][2], stride=_cfg[3][3])
            p *= _cfg[3][3]
            out_c = _cfg[3][1]
        else:
            self.layer4 = nn.Sequential()
        self.pool = nn.AvgPool2d(2, 2)
        W = in_h // (p * 2)
        self.fc1 = nn.Sequential(nn.Linear(out_c * W * W, 256), nn.BatchNorm1d(256))
        self.neuron2 = neuron_module()
        self.fc2 = nn.Linear(256, num_classes)
        self.merge = MergeTemporalDim(int(T / dt))
        self.expand = ExpandTemporalDim(int(T / dt))

    def make_layer(self, in_ch, out_ch, block_num, stride=1):
        shortcut = conv(in_ch, out_ch, 1, stride, 0, bias=False)
        layers = []
        layers.append(ResidualBlock(in_ch, out_ch, self.neuron_module, self.brN, stride, shortcut))
        for i in range(1, block_num):
            layers.append(ResidualBlock(out_ch, out_ch, self.neuron_module, self.brN))
        return nn.Sequential(*layers)

    def forward(self, input):
        if self.input_type == 'img':
            input = self.norm(input)
            input = add_dimention(input, int(self.T / self.dt))
        input = self.merge(input)
        #print("input_size: " + str(input.size()))

        x = self.pre_conv(input)
        #print("pre_conv_out_size: " + str(x.size()))
        #x = self.layer0_SAD(input)
        #x = self.layer0_M(x)
        x = self.neuron0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)

        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.neuron2(x)
        out = self.fc2(x)
        out = self.expand(out)
        return out


def build_neuron_function(type='LIFSpike', **kwargs):
    k = set(['T', 'thresh', 'tau', 'gama']) & set(kwargs.keys())
    class_func = LIFSpike
    return partial(class_func, **{_k: kwargs[_k] for _k in k})


# LIF神经元功能部分
class ZIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, gama):
        out = (input >= 0).float()  # 神经元的激活部分
        L = torch.tensor([gama])
        ctx.save_for_backward(input, out, L)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (input, out, others) = ctx.saved_tensors
        gama = others[0].item()
        grad_input = grad_output
        tmp = (1 / gama) * (1 / gama) * ((gama - input.abs()).clamp(min=0))
        grad_input = grad_input * tmp
        return grad_input, None


class LIFSpike(nn.Module):
    def __init__(self, T, thresh=1.0, tau=0.99, gama=1.0):
        super(LIFSpike, self).__init__()
        self.act = ZIF.apply
        self.thresh = thresh  # 阈值
        self.tau = tau  # 膜电位衰减参数
        self.gama = gama
        self.expand = ExpandTemporalDim(T)  # 调整张量形状
        self.merge = MergeTemporalDim(T)  # 调整张量形状
        self.T = T
        self._forward = lif_forward

    def forward(self, x):
        return self._forward(self, x)


class ExpandTemporalDim(nn.Module):
    def __init__(self, T, dt=1):
        super().__init__()
        self.T = T
        self.dt = dt

    def forward(self, x_seq: torch.Tensor):
        T = int(self.T/self.dt)
        y_shape = [T, int(x_seq.shape[0]/T)]
        y_shape.extend(x_seq.shape[1:])
        return x_seq.view(y_shape)


class MergeTemporalDim(nn.Module):
    def __init__(self, T, dt=1):
        super().__init__()
        self.T = T
        self.dt = dt

    def forward(self, x_seq: torch.Tensor):
        return x_seq.flatten(0, 1).contiguous()


def lif_forward(model, x):  # LIF 神经元前向过程，处理输入信号得到输出的核心
    x = model.expand(x)  # x是输入信号
    mem = 0  # 膜电位初始化为0
    spikes = []  # 脉冲记录的初始化
    for t in range(model.T):
        mem = mem * model.tau + x[t, ...]  # 膜电位自身的衰减与外来信号的刺激作用
        spike = model.act(mem - model.thresh, model.gama)  # 判断当前膜电位是否到阈值，是否发射脉冲
        mem = (1 - spike) * mem  # 膜电位重置
        spikes.append(spike)  # 更新脉冲记录
    x = torch.stack(spikes, dim=0)  # 脉冲记录整理成输出
    x = model.merge(x)
    return x


def main():
    device = torch.device("cuda:%s" % '0')  # 设备 "cuda:%s" % '0'

    num_labels = 10 # 标签（类别）数 cifar-10
    input_type = 'img'  # 数据类型-图像
    in_h, in_w, init_c = 32, 32, 3  # 图像样本高、宽像素数，色彩通道数
    train_dataset, val_dataset, znorm = cifar10()  # norm = ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))

    # 批大小，是否打乱顺序，加载数据的并发线程数，pin_memory=True - 数据转到GPU
    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=32, shuffle=True, num_workers=8, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=32, shuffle=False, num_workers=8, pin_memory=True)

    # 指定了模拟的时间长度是8个步
    NeuronFunction = build_neuron_function(type='LIFSpike', T=8, dt=1, thresh=1.0, tau=0.99, gama=1.0)
    model = ResNet(resnet_name='resnet19', T=8, dt=1, num_classes=num_labels, norm=znorm,
                   neuron_module=NeuronFunction, init_c=init_c, in_h=in_h, in_w=in_w, input_type=input_type)
    model.to(device)

    epochs = 400  #400
    best_acc = 0
    criterion = nn.CrossEntropyLoss().to(device)
    #optimizer = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    #optimizer = torch.optim.SGD(model.parameters(), lr=1e-4, momentum=0.9, weight_decay=5e-6)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 训练过程
    start_time = time.time()
    scaler = GradScaler()
    tr_acc_total, val_acc_total = [], []
    for epoch in range(epochs):
        total, correct = 0, 0
        for i, (images, labels) in enumerate(tqdm(train_loader)):
            #print("i: " + str(i))
            #if i > 0:
            #    break
            labels, images = labels.to(device), images.to(device)
            model.train()
            optimizer.zero_grad()
            with autocast():  # ?
                clean_outputs = model(images)  # 模型输出
                loss = criterion(clean_outputs.mean(0), labels)
            scaler.scale(loss).backward()
            _, predicted = clean_outputs.mean(0).cpu().max(1)  # 取到预测结果
            scaler.step(optimizer)
            scaler.update()

            correct += float(predicted.eq(labels.cpu()).sum().item())
            total += float(labels.size(0))
        scheduler.step()
        tr_acc = 100 * correct / total
        tr_acc_total.append(tr_acc)
        print("Epoch: [" + str(epoch + 1) + '/' + str(epochs) + '], Train acc=' + str(tr_acc))

        # validation
        total, correct = 0, 0
        model.eval()  # ?
        for batch_idx, (inputs, targets) in enumerate(tqdm(test_loader)):
            inputs = inputs.to(device)
            with torch.no_grad():
                outputs = model(inputs).mean(0)
            _, predicted = outputs.cpu().max(1)
            total += float(targets.size(0))
            correct += float(predicted.eq(targets).sum().item())
        val_acc = 100 * correct / total
        val_acc_total.append(val_acc)
        print("Epoch: [" + str(epoch + 1) + '/' + str(epochs) + '], Test acc=' + str(val_acc))
        if best_acc < val_acc:  # 记录历史最佳正确率
            best_acc = val_acc
        print("Best test acc=" + str(best_acc))
        end_time = time.time()
        print("Time consumption=" + str(end_time - start_time))
    
    tr_acc_total = torch.tensor(tr_acc_total)
    val_acc_total = torch.tensor(val_acc_total)

    torch.save(tr_acc_total, "DIF_resnet19_cifar10_trAcc_ex")
    torch.save(val_acc_total, "DIF_resnet19_cifar10_valAcc_ex")

    plt_curves("DIF_resnet19_cifar10_valAcc_ex", "DIF_resnet19_cifar10_valACC", "DIF_resnet19_cifar10_valACC_curve")


if __name__ == "__main__":
    main()
