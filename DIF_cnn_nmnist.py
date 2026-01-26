import time
import tonic
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from torchvision.datasets import MNIST, FashionMNIST
from functools import partial
from tqdm import tqdm
from torch.cuda.amp import autocast
from torch.cuda.amp import GradScaler as GradScaler


def nmnist(download=True):
    sensor_size = tonic.datasets.NMNIST.sensor_size
    transform = tonic.transforms.Compose(
        [tonic.transforms.Denoise(filter_time=10000),
         tonic.transforms.ToFrame(sensor_size=sensor_size, time_window=3000), ])
    train_dataset = tonic.datasets.NMNIST(save_to="~/Dataset/mnist", train=True, transform=transform)
    val_dataset = tonic.datasets.NMNIST(save_to="~/Dataset/mnist", train=False, transform=transform)
    return train_dataset, val_dataset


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
        return normalize1(X, self.mean, self.std)

    def extra_repr(self) -> str:
        return 'mean=%s, std=%s' % (self.mean, self.std)


def normalize1(tensor, mean, std):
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
        T = int(self.T / self.dt)
        x.unsqueeze_(1)
        return x.repeat(T, 1, 1, 1, 1)


class CNN0(nn.Module):
    def __init__(self, cnn_name, T, dt, brN,
                 num_classes, neuron_module, norm=None, init_c=1, in_h=28, in_w=28, input_type='img'):
        super(CNN0, self).__init__()
        assert (isinstance(neuron_module(), nn.Module))
        self.neuron_module = neuron_module
        self.input_type = input_type
        self.norm = TensorNormalization(0, 1)  # init_c == 1 mnist的情形
        self.T, self.dt = T, dt
        self.init_channels = init_c
        self.brN = brN

        # 最简CNN的结构
        #self.extractor = self._make_layers([16, 'A'])
        x = 4 * self.brN  # 16
        self.SAD_layer = Synapse_and_dendritic_layer(
            in_plane=self.init_channels, out_plane=x, kernel_size=3, stride=1, padding=1, bias=False)
        self.Mem_layer = Membrance_layer(in_plane=x, brN=self.brN, T=self.T)
        self.LIF_layer = self.neuron_module()
        self.AP_layer = nn.AvgPool2d(2)

        self.W = (in_h // 2) * (in_w // 2)
        self.init_channels = x // self.brN
        self.classifier = self._make_classifier(num_classes)

        self.merge = MergeTemporalDim(T, dt)
        self.expand = ExpandTemporalDim(T, dt)
        self.adddim = AddDim(T, dt)
        self.flatten = nn.Flatten()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                if m.kernel_size[0] > 1:
                    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                elif m.kernel_size[0] == 1:
                    nn.init.constant_(m.weight, 1.0)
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
                layers.append(Membrance_layer(in_plane=x, brN=self.brN, T=self.T))
                layers.append(self.neuron_module())
                self.init_channels = x // self.brN
        return nn.Sequential(*layers)
    
    def _make_classifier(self, num_class):
        print("ch: " + str(self.init_channels) + ", W: " + str(self.W))
        layer = [nn.Linear(self.init_channels * self.W, 128), self.neuron_module(),
                 nn.Linear(128, 64), self.neuron_module(),
                 nn.Linear(64, num_class)]
        return nn.Sequential(*layer)
    
    def forward(self, input):
        if self.input_type == 'img':
            input = self.norm(input)
            input = self.adddim(input)
        input = self.merge(input)

        #out = self.extractor(input)
        # print("extractor(_out_size: " + str(out.size()))
        out = self.SAD_layer(input)
        #print("SAD_out_size: " + str(out.size()))
        out = self.Mem_layer(out)
        #print("Mem_out_size: " + str(out.size()))
        out = self.LIF_layer(out)
        #print("LIF_out_size: " + str(out.size()))
        out = self.AP_layer(out)
        #print("AP_out_size: " + str(out.size()))

        out = self.flatten(out)
        #print("flatten_out_size: " + str(out.size()))
        out = self.classifier(out)
        #print("classifier_out_size: " + str(out.size()))
        out = self.expand(out)
        #print("expand_out_size: " + str(out.size()))
        return out
    
    def feature_maps(self, input):
        if self.input_type == 'img':
            input = self.norm(input)
            input = self.adddim(input)
        input = self.merge(input)
        SAD_out = self.SAD_layer(input)
        Mem_out = self.Mem_layer(SAD_out)
        LIF_out = self.LIF_layer(Mem_out)
        out = self.AP_layer(LIF_out)
        return SAD_out, Mem_out, LIF_out, out


class Synapse_and_dendritic_layer(nn.Module):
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


class Membrance_layer(nn.Module):
    def __init__(self, in_plane: int, brN: int, T: int):
        super().__init__()
        self.N, self.T = brN, T
        #nn.init.xavier_uniform()

        self.br_alpha = nn.Parameter(torch.randn(int(in_plane/brN), brN))
        self.mem_wt = nn.Parameter(torch.randn(int(in_plane/brN), brN))  # 膜权重初始化方式

    def forward(self, x: torch.Tensor):
        bs, ch, len = int(x.size()[0]/self.T), x.size()[1], x.size()[2]
        ch_new = ch // self.N
        out = torch.reshape(x, (bs, self.T, ch_new, self.N, len, len))
        # print("out: " + str(out.shape))

        '''# 树突记忆机制
        alphas = torch.pow(
            torch.tile(torch.reshape(self.br_alpha, (self.N, 1)), (1, self.T)),
            torch.flip(torch.arange(self.T).to("cuda:0"), [-1])
        )
        alphas = torch.reshape(alphas.T, (1, self.T, 1, self.N, 1, 1))
        #print("alphas: " + str(alphas.shape))
        #print(alphas[0,:,0,:,0,0])
        #out = torch.flip(torch.cumsum(out * alphas, dim=1), dims=[1])'''

        #for t in range(self.T):
        #    if t > 0:
        #        out[:,t,:] += torch.einsum('b c d h w, c d -> b c d h w', out[:,t-1,:], self.br_alpha)
        #print("out_a: " + str(out.shape))

        out = torch.reshape(out, (bs*self.T, ch_new, self.N, len, len))
        #weighted_out = torch.sum(out, dim=2)  # 简单和（已检验的做法）
        weighted_out = torch.einsum('b c d h w, c d -> b c h w', out, self.mem_wt)  # 树突简单和变为加权和
        #print("    Membrance ouput: " + str(weighted_out.shape))
        return weighted_out


def build_neuron_function(type='LIFSpike', **kwargs):
    k = set(['T', 'thresh', 'tau', 'gama']) & set(kwargs.keys())
    class_func = LIFSpike
    return partial(class_func, **{_k: kwargs[_k] for _k in k})


# LIF神经元功能部分
class ZIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, gama):
        out = (input >= 0).float()  # 根据阈值决定发射与否并保存为01数据
        L = torch.tensor([gama])
        ctx.save_for_backward(input, out, L)  # 保存前向传播中需要用于反向传播的数据
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (input, out, others) = ctx.saved_tensors
        gama = others[0].item()
        grad_input = grad_output  # 输出的梯度
        tmp = (1 / gama) * (1 / gama) * ((gama - input.abs()).clamp(min=0))  # clamp用于范围限制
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
        T = int(self.T / self.dt)
        y_shape = [T, int(x_seq.shape[0] / T)]
        y_shape.extend(x_seq.shape[1:])
        return x_seq.view(y_shape)


class MergeTemporalDim(nn.Module):
    def __init__(self, T, dt=1):
        super().__init__()
        self.T = T
        self.dt = dt

    def forward(self, x_seq: torch.Tensor):
        return x_seq.flatten(0, 1).contiguous()


def lif_forward(model, x):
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


def nmnist_preprocess(inputs, T):
    bs, tN, chN, h, w = inputs.size()[0], inputs.size()[1], inputs.size()[2], inputs.size()[3], inputs.size()[4]
    Num = int(tN / T)

    # inputs[:, Num*T-1, :, :, :] += torch.sum(inputs[:, Num*T:tN, :, :, :], dim=1)
    # inputs = inputs[:, :Num*T, :, :, :]
    # inputs = torch.sum(inputs.reshape(bs, Num, T, chN, h, w), dim=1)
    # print("output shape: " + str(inputs.shape))  # (100, 8, 2, 34, 34)
    # for i in range(T):
    #    plt.imsave('images/item2-'+str(i)+'.png', inputs[0, i, 0], cmap='gray')
    inputs = torch.sum(inputs, dim=1)
    return inputs


def restore_the_spike_data():
    train_dataset, val_dataset = nmnist()
    train_loader = DataLoader(
        train_dataset, batch_size=100, shuffle=True, collate_fn=tonic.collation.PadTensors(batch_first=True),
        num_workers=8)
    test_loader = DataLoader(
        val_dataset, batch_size=10000, shuffle=False, collate_fn=tonic.collation.PadTensors(batch_first=True),
        num_workers=8)

    '''for i, (images, labels) in enumerate(train_loader):
        print("images: " + str(images.size()))
        print("labels: " + str(labels.size()))
        torch.save(images,"trainX"+str(i+1))
        torch.save(labels,"trainY"+str(i+1))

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
        torch.save(labels,"testY")'''

    trainY1 = torch.zeros(60000)
    for i in range(600):
        trainY_temp = torch.load("trainY" + str(i + 1))
        trainY1[100 * i:100 * (i + 1)] = trainY_temp
    torch.save(trainY1, "trainY_60000")


def main():
    device = torch.device("cuda:%s" % '0')
    # device = torch.device("cpu")  # 设备 "cuda:%s" % '0'

    num_labels = 10  # 标签（类别）数
    input_type = 'img'  # 数据类型-图像
    in_h, in_w, init_c = 34, 34, 2  # 图像样本高、宽像素数，色彩通道数
    trainX, trainY = nmnist_preprocess(
        torch.load("nminst_trainX1", weights_only=True), T=8), torch.load("nminst_trainY", weights_only=True)
    for i in range(5):
        trainX_temp = nmnist_preprocess(torch.load("nminst_trainX" + str(i + 2), weights_only=True), T=8)
        trainX = torch.cat((trainX, trainX_temp), dim=0)
    train_dataset = torch.utils.data.TensorDataset(trainX, torch.tensor(trainY, dtype=torch.int64))
    testX, testY = nmnist_preprocess(
        torch.load("nminst_testX", weights_only=True), T=8), torch.load("nminst_testY", weights_only=True)
    val_dataset = torch.utils.data.TensorDataset(testX, torch.tensor(testY, dtype=torch.int64))
    znorm = None
    print("Preprocess completed.")

    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=100, shuffle=False, num_workers=8)
    test_loader = torch.utils.data.DataLoader(val_dataset, batch_size=100, shuffle=False, num_workers=8)

    # 指定了模拟的时间长度是8个步
    NeuronFunction = build_neuron_function(type='LIFSpike', T=8, dt=1, thresh=1.0, tau=0.99, gama=1.0)
    model = CNN0(cnn_name='16c3p2-f128-f64', T=8, dt=1, brN=4, num_classes=num_labels, norm=znorm, neuron_module=NeuronFunction,
                init_c=init_c, in_h=in_h, in_w=in_w, input_type=input_type)
    model.to(device)

    epochs = 200
    best_acc = 0
    criterion = nn.CrossEntropyLoss().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=5e-2, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 训练过程
    start_time = time.time()
    scaler = GradScaler()  # ?
    tr_acc_total, val_acc_total = [], []
    for epoch in range(epochs):
        # training
        total, correct = 0, 0  # 样本总数与分类正确的样本数的记录
        for i, (images, labels) in enumerate(tqdm(train_loader)):
            labels, images = labels.to(device), images.to(device)  # 数据及标签放到设备上
            # print("Input: ")
            # print("images: " + str(images.size()))  # input tensor - (bs=64, 8, 2, 34, 34)

            model.train()  # 训练模型
            optimizer.zero_grad()  # 优化器初始化
            with autocast():  # ?
                clean_outputs = model(images)  # 模型输出
                # print("dtype: " + str(labels.dtype))
                loss = criterion(clean_outputs.mean(0), labels)  # 用损失函数，根据输出和标签得误差值
            scaler.scale(loss).backward()  # 进行梯度下降
            _, predicted = clean_outputs.mean(0).cpu().max(1)  # 取到预测结果
            scaler.step(optimizer)
            scaler.update()

            correct += float(predicted.eq(labels.cpu()).sum().item())
            total += float(labels.size(0))
        scheduler.step()
        tr_acc = 100 * correct / total
        print("Epoch: [" + str(epoch + 1) + '/' + str(epochs) + '], Train acc=' + str(tr_acc))
        tr_acc_total.append(tr_acc)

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
        print("Epoch: [" + str(epoch + 1) + '/' + str(epochs) + '], Test acc=' + str(val_acc))
        val_acc_total.append(val_acc)
        if best_acc < val_acc:  # 记录历史最佳正确率
            best_acc = val_acc
        print("Best test acc=" + str(best_acc))
        end_time = time.time()
        print("Time consumption=" + str(end_time - start_time))
    
    tr_acc_total = torch.tensor(tr_acc_total)
    val_acc_total = torch.tensor(val_acc_total)

    torch.save(tr_acc_total, "DIF_cnn0_nmnist_trAcc")
    torch.save(val_acc_total, "DIF_cnn0_nmnist_valAcc")


if __name__ == "__main__":
    main()
    # restore_the_spike_data()
