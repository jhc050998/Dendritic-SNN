import time
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from torchvision.datasets import MNIST, FashionMNIST
from functools import partial
from tqdm import tqdm
from torch.cuda.amp import autocast
from torch.cuda.amp import GradScaler as GradScaler


def mnist(download=True):  # 取数据，MNIST
    aug = [transforms.RandomCrop(28, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()]
    transform_train = transforms.Compose(aug)
    transform_test = transforms.Compose([transforms.ToTensor(), ])
    train_dataset = MNIST(root='~/Dataset/mnist', train=True, download=download, transform=transform_train)
    val_dataset = MNIST(root='~/Dataset/mnist', train=False, download=download, transform=transform_test)
    norm = (0, 1)
    return train_dataset, val_dataset, norm


def fmnist(download=True):  # 取数据，fashionMNIST
    aug = [transforms.RandomCrop(28, padding=4), transforms.RandomHorizontalFlip(), transforms.ToTensor()]
    transform_train = transforms.Compose(aug)
    transform_test = transforms.Compose([transforms.ToTensor(), ])
    train_dataset = FashionMNIST(root='~/Dataset/mnist', train=True, download=download, transform=transform_train)
    val_dataset = FashionMNIST(root='~/Dataset/mnist', train=False, download=download, transform=transform_test)
    norm = (0, 1)
    return train_dataset, val_dataset, norm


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
        self.norm = TensorNormalization(0, 1)
        self.T, self.dt = T, dt
        self.init_channels = init_c
        self.brN = brN
        self.plt_feature_map = False

        # 最简CNN的结构
        x = 4 * self.brN  # 16
        self.SAD_layer = Synapse_and_dendritic_layer(
            in_plane=self.init_channels, out_plane=x, kernel_size=(3, 3), stride=1, padding=1, in_width=in_h,
            bias=False)
        self.Mem_layer = Membrance_layer(in_plane=x, brN=self.brN, T=self.T)
        #self.SAD_layer = nn.Conv2d(self.init_channels, x, kernel_size=(3, 3), padding=1)
        #self.Mem_layer = nn.BatchNorm2d(x)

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
                pass
                #nn.init.constant_(m.weight, 0.0)
                # nn.init.uniform_(m.weight, a=0, b=1)
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                # if m.kernel_size[0] > 1:
                #    nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                # elif m.kernel_size[0] == 1:
                #    nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, val=1)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _make_classifier(self, num_class):
        print("ch: " + str(self.init_channels) + ", W: " + str(self.W))
        layer = [nn.Linear(self.init_channels * self.W, 128), self.neuron_module(),
                 nn.Linear(128, 64), self.neuron_module(),
                 nn.Linear(64, num_class)]
        return nn.Sequential(*layer)

    def forward(self, input):
        if self.input_type == 'img':
            # print("input sample: " + str(input[77, 0, 17, 10:17]))
            input = self.norm(input)
            # print("input sample: " + str(input[77, 0, 17, 10:17]))
            input = self.adddim(input)  # add timeline
        input = self.merge(input)  # merge timeline and batch
        # print("SAD_layer wt shape: " + str(self.SAD_layer.syn_wt.shape))
        #print("SAD_layer denWt shape: " + str(self.SAD_layer.den.weight.shape))
        #print("SAD_layer denWt sample: " + str(self.SAD_layer.den.weight[1]))

        # print("input_size: " + str(input.size()))  # (1024, 1, 28, 28)
        # print("input sample: " + str(input[77, 0, 17, 10:17]))
        if self.plt_feature_map:
            plt_fmaps(input[0, 0], "inputs0_0.png")  # timestep=0
            plt_fmaps(input[128, 0], "inputs0_1.png")  # timestep=1
        ###plt_fmaps(input[256, 0], "inputs0_2.png")
        ###plt_fmaps(input[384, 0], "inputs0_3.png")
        # print("forward wt sample: " + str(self.SAD_layer.syn_wt[7, 17, 10:17]))
        # print("forward input sample: " + str(input[777, 0, 17, 10:17]))
        out = self.SAD_layer(input)
        #print("SAD_out_size: " + str(out.size()))  # (1024, 16, 28, 28)
        # print("forward output sample: " + str(out[777, 7, 17, 10:17]))
        if self.plt_feature_map:
            plt_fmaps(out[0, 0], "SAD_out0_0.png")
            ###plt_fmaps(out[128, 0], "SAD_out0_1.png")

        out = self.Mem_layer(out)
        # print("Mem_out_size: " + str(out.size()))
        if self.plt_feature_map:
            plt_fmaps(out[0, 0], "Mem_out0_0.png")
        out = self.LIF_layer(out)
        # print("LIF_out_size: " + str(out.size()))
        if self.plt_feature_map:
            plt_fmaps(out[0, 0], "LIF_out0_0.png")
        out = self.AP_layer(out)
        # print("AP_out_size: " + str(out.size()))

        out = self.flatten(out)
        # print("flatten_out_size: " + str(out.size()))
        out = self.classifier(out)
        # print("classifiers: " + str(
        #    self.classifier[0].weight.shape) + ", " + str(
        #        self.classifier[2].weight.shape) + ", " + str(self.classifier[4].weight.shape))

        # print("classifier_out_size: " + str(out.size()))
        out = self.expand(out)
        # print("expand_out_size: " + str(out.size()))
        ###print(" ")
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
    def __init__(self, in_plane, out_plane, kernel_size, stride, padding, in_width, bias=True):
        super(Synapse_and_dendritic_layer, self).__init__()
        self.in_plane = in_plane
        self.in_width = in_width
        ##self.syn_wt = nn.Conv2d(in_plane, out_plane, kernel_size=(1, 1), stride=(1, 1), padding=0)
        self.syn_wt = nn.Parameter(torch.rand(1, in_plane, out_plane, in_width, in_width))
        self.syn_b = nn.Parameter(torch.zeros(1, in_plane, out_plane, in_width, in_width))
        #self.syn_wt = nn.Parameter((torch.sign(torch.rand(out_plane, in_width, in_width) - 0.5) + 1.0) / 2.0)  # 0 or 1
        #self.syn_b = nn.Parameter((torch.sign(torch.rand(out_plane, in_width, in_width) - 0.5) + 1.0) / 2.0)
        # plt_fmaps(self.syn_wt[0], "syn_wt.png")
        # plt_fmaps(self.syn_b[0], "syn_b.png")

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
        #x = x * 1.0
        # print("layer wt sample: " + str(self.syn_wt[7, 17, 10:17]))
        # print("layer input sample: " + str(x[777, 0, 17, 10:17]))
        bs = x.shape[0]
        #print(x.shape)
        x = x.reshape(bs, self.in_plane, 1, self.in_width, self.in_width)
        #print(x.shape)
        #print(self.syn_wt.shape)
        out = torch.sum(self.syn_wt * x + self.syn_b, dim=1)  # 突触加权操作
        ###plt_fmaps(out[0, 0], "SAD_ m1_0_0.png")
        # plt_fmaps(out[128, 0], "SAD_ m1_0_1.png")
        # print("layer out sample: " + str(out[777, 7, 17, 10:17]))
        out = self.syn_sig(out) + 1e-8  # 突触激活操作
        ###plt_fmaps(out[0, 0], "SAD_ m2_0_0.png")
        # plt_fmaps(out[128, 0], "SAD_ m2_0_1.png")

        ###plt_fmaps(torch.log(out)[0, 0], "SAD_ m3-1log_0_0.png")
        #print("SAD_m3log shape: " + str(torch.log(out).shape))
        ###plt_fmaps(self.den(torch.log(out))[0, 0], "SAD_ m3-2den_0_0.png")
        #print("SAD_m3den shape: " + str(self.den(torch.log(out)).shape))
        out = torch.exp(self.den(torch.log(out)))  # 树突的连乘
        ###plt_fmaps(out[0, 0], "SAD_ m3_0_0.png")
        out = self.bn(out)
        ###plt_fmaps(out[0, 0], "SAD_ m4_0_0.png")
        #print("Dendritic ouput: " + str(out.shape))
        return out


class Membrance_layer(nn.Module):
    def __init__(self, in_plane: int, brN: int, T: int):
        super().__init__()
        self.N, self.T = brN, T
        # nn.init.xavier_uniform()

        self.br_alpha = nn.Parameter(torch.randn(int(in_plane / brN), brN))
        self.mem_wt = nn.Parameter(torch.randn(int(in_plane / brN), brN) * 0.1)  # 膜权重初始化方式

    def forward(self, x: torch.Tensor):
        bs, ch, len = int(x.size()[0] / self.T), x.size()[1], x.size()[2]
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

        # for t in range(self.T):
        #    if t > 0:
        #        out[:,t,:] += torch.einsum('b c d h w, c d -> b c d h w', out[:,t-1,:], self.br_alpha)
        # print("out_a: " + str(out.shape))

        out = torch.reshape(out, (bs * self.T, ch_new, self.N, len, len))
        weighted_out = torch.sum(out, dim=2)  # 简单和（已检验的做法）
        #weighted_out = torch.einsum('b c d h w, c d -> b c h w', out, self.mem_wt)  # 树突简单和变为加权和
        # print("    Membrance ouput: " + str(weighted_out.shape))
        return weighted_out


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


def lif_forward(model, x):  # LIF 神经元前向过程，处理输入信号得到输出的核心
    x = model.expand(x)  # x是输入信号
    mem = 0  # 膜电位初始化为0
    spikes = []  # 脉冲记录的初始化
    for t in range(model.T):
        mem = mem * model.tau + x[t, ...]  # 膜电位自身的衰减与外来信号的刺激作用
        spike = model.act(mem - model.thresh, model.gama)  # 判断当前膜电位是否到阈值，是否发射脉冲  model.thresh
        mem = (1 - spike) * mem  # 膜电位重置
        spikes.append(spike)  # 更新脉冲记录
    x = torch.stack(spikes, dim=0)  # 脉冲记录整理成输出
    x = model.merge(x)
    return x


def main():
    device = torch.device("cuda:%s" % '0')
    #device = torch.device("cpu")  # 设备 "cuda:%s" % '0'

    num_labels = 10  # 标签（类别）数
    input_type = 'img'  # 数据类型-图像
    in_h, in_w, init_c = 28, 28, 1  # 图像样本高、宽像素数，色彩通道数
    train_dataset, val_dataset, znorm = mnist()  # norm = (0, 1)
    znorm = None
    bs = 128

    # 批大小，是否打乱顺序，加载数据的并发线程数，pin_memory=True - 数据转到GPU
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=bs, shuffle=True, num_workers=8)
    test_loader = torch.utils.data.DataLoader(val_dataset, batch_size=bs, shuffle=False, num_workers=8)

    # 指定了模拟的时间长度是8个步
    NeuronFunction = build_neuron_function(type='LIFSpike', T=8, dt=1, thresh=1.0, tau=0.99, gama=1.0)
    model = CNN0(cnn_name='16c3p2-f128-f64', T=8, dt=1, brN=1, num_classes=num_labels, norm=znorm,
                 neuron_module=NeuronFunction,
                 init_c=init_c, in_h=in_h, in_w=in_w, input_type=input_type)
    model.to(device)

    epochs = 100  # 100
    best_acc = 0
    criterion = nn.CrossEntropyLoss().to(device)
    # optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-6)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 训练过程
    start_time = time.time()
    scaler = GradScaler()  # ?
    tr_acc_total, val_acc_total = [], []
    for epoch in range(epochs):
        total, correct = 0, 0  # 样本总数与分类正确的样本数的记录
        for i, (images, labels) in enumerate(tqdm(train_loader)):
            #print("i: " + str(i))
            #if i > 0:
            #    break
            if epoch == 0 and i == 0:
                model.plt_feature_map = True
            elif epoch == 10 and i == 100:
                model.plt_feature_map = True
            elif epoch == 99 and i == 400:
                model.plt_feature_map = True
            else:
                model.plt_feature_map = False
            labels, images = labels.to(device), images.to(device)  # 数据及标签放到设备上
            # print("images_size: " + str(images.size()))  # (128, 1, 28, 28)
            # print("images_sample: " + str(images[0, 0, 11]))  # 0-1
            # plt_fmaps(images[0, 0], "images0.png")
            model.train()  # 训练模型
            optimizer.zero_grad()  # 优化器初始化
            with autocast():  # ?
                clean_outputs = model(images)  # 模型输出
                # print("clean_outputs_size: " + str(clean_outputs.size()))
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

    # 输出特征图
    '''fm_SAD, fm_Mem, fm_LIF, fm_AP = [], [], [], []
    for batch_idx, (inputs, targets) in enumerate(tqdm(test_loader)):
        if(batch_idx < 1):
            print("batch_idx: " + str(batch_idx))
            inputs = inputs.to(device)
            with torch.no_grad():
                fm_SAD, fm_Mem, fm_LIF, fm_AP = model.feature_maps(inputs)
                print("fm_SAD_size: " + str(fm_SAD.size()))
                print("fm_Mem_size: " + str(fm_Mem.size()))
                print("fm_LIF_size: " + str(fm_LIF.size()))
                print("fm_AP_size: " + str(fm_AP.size()))
    torch.save(fm_SAD, "DIF_cnn0_fm_SAD")
    torch.save(fm_Mem, "DIF_cnn0_fm_Mem")
    torch.save(fm_LIF, "DIF_cnn0_fm_LIF")
    torch.save(fm_AP, "DIF_cnn0_fm_AP")'''

    tr_acc_total = torch.tensor(tr_acc_total)
    val_acc_total = torch.tensor(val_acc_total)

    torch.save(tr_acc_total, "DIF_cnn0_mnist_trAcc")
    torch.save(val_acc_total, "DIF_cnn0_mnist_valAcc")


if __name__ == "__main__":
    main()
    # Mt0 = torch.randn(100, 10)
    # torch.save(Mt0, "test")

    # test_M = torch.load("test")
    # print(test_M.shape)

    # valAcc = torch.tensor(torch.load("DIF_vgg5_fmnist_valAcc"))
    # print(valAcc.shape)
