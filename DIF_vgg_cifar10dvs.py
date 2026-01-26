import os
import random
import time
import numpy as np
import tonic
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from functools import partial
from tqdm import tqdm
from torch.cuda.amp import autocast
from torch.cuda.amp import GradScaler as GradScaler


scaler = GradScaler()
device = torch.device("cuda:%s" % '0')  # 设备 "cuda:%s" % '0'


def seed_all(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 多GPU情形
    torch.backends.cudnn.benchmark = False  # torch版本问题
    torch.backends.cudnn.deterministic = True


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


def cifar10dvs(download=True):
    sensor_size = tonic.datasets.CIFAR10DVS.sensor_size
    transform = tonic.transforms.Compose(
        [tonic.transforms.Denoise(filter_time=10000), tonic.transforms.ToFrame(sensor_size=sensor_size, time_window=3000), ])
    dataset = tonic.datasets.CIFAR10DVS(save_to="~/Dataset/cifar", transform=transform)
    return dataset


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
    if mean.device != tensor.device:
        mean = mean.to(tensor.device)
        std = std.to(tensor.device)
    return tensor.sub(mean).div(std)


class AddDim(nn.Module):
    def __init__(self, T, dt):
        super().__init__()
        self.T = T
        self.dt = dt

    def forward(self, x: torch.Tensor):
        T = int(self.T/self.dt)
        x.unsqueeze_(1)
        return x.repeat(T, 1, 1, 1, 1)


class VGG(nn.Module):
    def __init__(self, vgg_name, T, dt,
                 num_classes, neuron_module, norm=None, init_c=3, in_h=32, in_w=32, input_type='img'):
        super(VGG, self).__init__()
        assert (isinstance(neuron_module(), nn.Module))
        self.neuron_module = neuron_module
        self.input_type = input_type
        self.norm = TensorNormalization(0, 2)  # init_c == 1 mnist的情形
        self.T, self.dt = T, dt
        self.init_channels = init_c
        self.brN = 2

        # vgg11的结构
        self.pre_layer = self._make_layers(['A', 'A'])
        self.layer1 = self._make_layers([64, 'A'])
        self.layer2 = self._make_layers([128, 256, 'A'])
        self.layer3 = self._make_layers([512, 512, 512, 'A'])
        self.layer4 = self._make_layers([512, 512])
        self.layer5 = self._make_layers([])
        self.W = (in_h // 4 // 2 // 2 // 2) * (in_w // 4 // 2 // 2 // 2)  # vgg5对应情形 //就是除法
        self.classifier = self._make_classifier(num_classes)

        self.merge = MergeTemporalDim(T, dt)
        self.expand = ExpandTemporalDim(T, dt)
        self.adddim = AddDim(T, dt)
        self.flatten = nn.Flatten()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, val=1)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _make_layers(self, cfg):
        layers = []
        for x in cfg:
            if x == 'A':
                layers.append(nn.AvgPool2d(2))
            else:
                #layers.append(nn.Conv2d(self.init_channels, x, kernel_size=(3, 3), padding=1))
                #layers.append(nn.BatchNorm2d(x))

                layers.append(Synapse_and_dendritic_layer(
                    in_plane=self.init_channels, out_plane=x, kernel_size=3, stride=1, padding=1, bias=False))
                layers.append(Membrance_layer(out_plane=int(x / self.brN), brN=self.brN))
                layers.append(self.neuron_module())
                self.init_channels = x // self.brN
        return nn.Sequential(*layers)

    def _make_classifier(self, num_class):
        #print("ch: " + str(self.init_channels) + ", W: " + str(self.W))
        layer = [nn.Linear(self.init_channels * self.W, 4096), self.neuron_module(),
                 nn.Linear(4096, 4096), self.neuron_module(),
                 nn.Linear(4096, num_class)]
        return nn.Sequential(*layer)

    def forward(self, input):
        if self.input_type == 'img':
            input = self.norm(input)
            input = self.adddim(input)
        input = self.merge(input)
        #print("input_size: " + str(input.size()))
        #print("input_sample: " + str(input[177, 0, 17, :]))
        out = self.pre_layer(input)
        out = self.layer1(out)
        #print("ly1_out_size: " + str(out.size()))
        #print("ly1_out_sample: " + str(out[177, 27, 7, :]))
        out = self.layer2(out)
        #print("ly2_out_size: " + str(out.size()))
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        #print("ly5_out_size: " + str(out.size()))
        out = self.flatten(out)
        #print("flatten_out_size: " + str(out.size()))
        out = self.classifier(out)
        #print("classifier_out_size: " + str(out.size()))
        out = self.expand(out)
        #print("expand_out_size: " + str(out.size()))
        return out


class Synapse_and_dendritic_layer(nn.Module):  # AND
    def __init__(self, in_plane, out_plane, kernel_size, stride, padding, bias=True):
        super(Synapse_and_dendritic_layer, self).__init__()
        self.syn_wt = nn.Conv2d(in_plane, out_plane, kernel_size=(1, 1), stride=(1, 1), padding=0)
        self.syn_sig = nn.Sigmoid()  # 突触激活操作
        self.den = nn.Conv2d(
            out_plane, out_plane, kernel_size=kernel_size, stride=stride, padding=padding, bias=bias)  # 树突操作
        torch.nn.init.constant_(self.den.weight, 1)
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
    def __init__(self, out_plane, brN: int):
        super().__init__()
        self.N = brN
        # self.bn = nn.BatchNorm2d(out_plane)

    def forward(self, x: torch.Tensor):
        bs_T, ch, len = x.size()[0], x.size()[1], x.size()[2]
        ch_new = ch // self.N
        out = torch.reshape(x, (bs_T, ch_new, self.N, len, len))
        out = torch.sum(out, dim=2)
        # out = self.bn(out)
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
    #print("LIF_input_x_size: " + str(x.size()))
    x = model.expand(x)  # x是输入信号
    #print("expanded_x_size: " + str(x.size()))
    #print("expand_x_sample: " + str(x[:, 0, 7, 17, 17]))
    mem = 0  # 膜电位初始化为0
    spikes = []  # 脉冲记录的初始化
    for t in range(model.T):
        #print("time_step: " + str(t+1))
        mem = mem * model.tau + x[t, ...]  # 膜电位自身的衰减与外来信号的刺激作用
        #print("mem_size: " + str(mem.size()))
        #print("mem_sample: " + str(mem[0, 7, 17, 17]))
        spike = model.act(mem - model.thresh, model.gama)  # 判断当前膜电位是否到阈值，是否发射脉冲
        #print("spike_size: " + str(spike.size()))
        #print("spike_sample: " + str(spike[0, 7, 17, 17]))
        mem = (1 - spike) * mem  # 膜电位重置
        #print("mem_sample_reset: " + str(mem[0, 7, 17, 17]))
        spikes.append(spike)  # 更新脉冲记录
        #print(" ")
    x = torch.stack(spikes, dim=0)  # 脉冲记录整理成输出
    #print("stack_spikes_size: " + str(x.size()))
    #print("stack_spikes_sample: " + str(x[:, 0, 7, 17, 17]))
    x = model.merge(x)
    #print("merged_x_size: " + str(x.size()))
    #print(" ")
    return x

internal_state = {}
fx = {}
neuron_input = {}

if_dlif = False


def dlif_forward_for_V(model, x):
    global internal_state, fx, neuron_input, if_dlif
    x = model.expand(x)
    mem = 0.
    spikes = []
    mems = []
    f = []
    xx = []
    for t in range(model.T):
        if if_dlif:
            dmem = mem * (model.tau - 1) + x[t, ...] * model.p[t]
        else:
            dmem = mem * (model.tau - 1) + x[t, ...]
        mem = mem + dmem
        spike = model.act(mem - model.thresh, model.gama)
        sub = spike * mem
        mem = mem - sub
        spikes.append(spike)
        mems.append(mem)
        f.append(dmem - sub)
        xx.append(x[t, ...])
    x = torch.stack(spikes, dim=0)
    x = model.merge(x)
    internal_state['last'] = torch.stack(mems, dim=0)
    fx['last'] = torch.stack(f, dim=0)
    neuron_input['last'] = torch.stack(xx, dim=0)
    return x


def restore_the_spike_data():
    device = torch.device("cuda:%s" % '0')

    dataset = cifar10dvs()
    data_loader = DataLoader(
        dataset, batch_size=100, shuffle=True, collate_fn=tonic.collation.PadTensors(batch_first=True), )

    start_time = time.time()
    for i, (images, labels) in enumerate(data_loader):
        labels, images = labels.to(device), images.to(device)
        print("i: " + str(i+1))
        #if i >= 3:
        #    break

        print("images: " + str(images.size()))
        print("labels: " + str(labels.size()))
        torch.save(torch.sum(images, dim=1), "trainX" + str(i+1))
        torch.save(labels, "trainY" + str(i+1))

        end_time = time.time()
        print("Time consumption=" + str(end_time - start_time))

    '''
    trainX1 = torch.zeros(10000, 102, 2, 34, 34)
    for i in range(100):
        print(i)
        trainX_temp = torch.load("trainX"+str(i+501))
        if trainX_temp.size()[1] == 104:
            print("***")
            trainX_temp[:, 102, :, :, :] += trainX_temp[:, 103, :, :, :]

        print("train: " + str(trainX1[100*i:100*(i+1), :, :, :, :].size()))
        print("train_temp: " + str(trainX_temp[:, 0:103, :, :, :].size()))
        trainX1[100*i:100*(i+1), :, :, :, :] = trainX_temp[:, 0:102, :, :, :]
    torch.save(trainX1, "trainX_10000_6")
    print(trainX1.size())


    for i, (images, labels) in enumerate(tqdm(test_loader)):
        print("images: " + str(images.size()))
        print("labels: " + str(labels.size()))
        torch.save(images,"testX")
        torch.save(labels,"testY")

    trainY1 = torch.zeros(60000)
    for i in range(600):
        trainY_temp = torch.load("trainY" + str(i + 1))
        trainY1[100 * i:100 * (i + 1)] = trainY_temp
    torch.save(trainY1, "trainY_60000")
    '''


def cifar10dvs_preprocess(inputs, T):
    print("inputs: " + str(inputs.size()))  # (10, 450(可变), 2, 128, 128)
    bs, tN, chN, h, w = inputs.size()[0], inputs.size()[1], inputs.size()[2], inputs.size()[3], inputs.size()[4]
    Num = int(tN / T)
 
    # inputs[:, Num*T-1, :, :, :] += torch.sum(inputs[:, Num*T:tN, :, :, :], dim=1)
    # inputs = inputs[:, :Num*T, :, :, :]
    # inputs = torch.sum(inputs.reshape(bs, Num, T, chN, h, w), dim=1)
    # print("output shape: " + str(inputs.shape))  # (100, 8, 2, 34, 34)
    #for i in range(T):
    #    plt.imsave('images/item2-'+str(i)+'.png', inputs[0, i, 0], cmap='gray')
    inputs = torch.sum(inputs, dim=1)
    #for i in range(bs):
    #    plt.imsave('images/item-'+str(i)+'.png', inputs[i, 0], cmap='gray')
    return inputs



def main():
    num_labels = 10  # 标签（类别）数
    input_type = 'img'  # 数据类型-图像
    in_h, in_w, init_c = 128, 128, 2  # 图像样本高、宽像素数，色彩通道数

    seed = 42
    seed_all(seed)
    dt = 1  # 时间粒度

    # 批大小，是否打乱顺序，加载数据的并发线程数，pin_memory=True - 数据转到GPU
    trainX, trainY = torch.load("cifar10dvs_trainX"), torch.load("cifar10dvs_trainY")
    testX, testY = torch.load("cifar10dvs_testX"), torch.load("cifar10dvs_testY")

    train_dataset = torch.utils.data.TensorDataset(trainX, torch.tensor(trainY, dtype=torch.int64))
    val_dataset = torch.utils.data.TensorDataset(testX, torch.tensor(testY, dtype=torch.int64))

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=16, shuffle=True, num_workers=8, pin_memory=True)
    test_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=16, shuffle=False, num_workers=8, pin_memory=True)
    znorm = None

    # 指定了模拟的时间长度是8个步
    NeuronFunction = build_neuron_function(type='LIFSpike', T=8, dt=dt, thresh=1.0, tau=0.99, gama=1.0)
    model = VGG(vgg_name='vgg11', T=8, dt=dt, num_classes=num_labels, norm=znorm, neuron_module=NeuronFunction,
                init_c=init_c, in_h=in_h, in_w=in_w, input_type=input_type)
    model.to(device)

    last_lif_module = None
    lif_modules = nn.ModuleList()
    for n, m in model.named_modules():
        if isinstance(m, nn.Module) and hasattr(m, '_forward'):
            last_lif_module = m
        if isinstance(m, nn.Linear):
            last_weight_layer = m
        if isinstance(m, LIFSpike):
            lif_modules.append(m)

    epochs = 200  # 训练轮数
    best_acc = 0  # 记录最好正确率
    criterion = nn.CrossEntropyLoss().to(device)  # 损失函数
    #optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=5e-6)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=5e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    last_lif_module._forward = dlif_forward_for_V

    # 训练过程
    start_time = time.time()
    tr_acc_total, val_acc_total = [], []
    for epoch in range(epochs):
        total, correct = 0, 0  # 样本总数与分类正确的样本数的记录
        for i, (images, labels) in enumerate(tqdm(train_loader)):
            labels, images = labels.to(device), images.to(device)  # 数据及标签放到设备上
            model.train()  # 训练模型
            optimizer.zero_grad()  # 优化器初始化
            with autocast():  # ?
                clean_outputs = model(images)  # 模型输出
                loss = criterion(clean_outputs.mean(0), labels)  # 用损失函数，根据输出和标签得误差值
            scaler.scale(loss).backward()  # 进行梯度下降
            _, predicted = clean_outputs.mean(0).cpu().max(1)  # 取到预测结果
            scaler.step(optimizer)
            scaler.update()

            correct += float(predicted.eq(labels.cpu()).sum().item())
            total += float(labels.size(0))
        scheduler.step()
        tr_acc = 100 * correct / total
        tr_acc_total.append(tr_acc)
        print("Epoch: [" + str(epoch + 1) + '/' + str(epochs) + '], Train acc=' + str(tr_acc))

        # validation (每训练完一轮都进行一次测试)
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
    
    torch.save(tr_acc_total, "DIF_vgg11_cifar10dvs_trAcc")
    torch.save(val_acc_total, "DIF_vgg11_cifar10dvs_valAcc")


if __name__ == "__main__":
    main()
    #print(torch.__version__)
