# DN<sup>2</sup>S: Non-Linear Dendritic Computation Integrated with Spiking Neural Networks for Neuromorphic Visual Information Processing

This is the official code repository for the paper: DN<sup>2</sup>S: Non-Linear Dendritic Computation Integrated with Spiking Neural Networks for Neuromorphic Visual Information Processing

In our paper, we introduce:

- **A novel brain-inspired dendritic spiking neural model:** The model combines dendritic nonlinear computation and spike representation in a novel way specialized for vision tasks. Dendritic nonlinear spiking neuron (DNSN) is a component spiking neural model with a complex dendritic structure that includes dendritic nonlinear (DN) and Dendritic memory (DM) modules.

<p align="center">
<img src="images/neurons.png" width="85%" height="85%" />
</p>

- **Deep network architectures constructed based on DNSN:** A DNSN captures a patch of the input image flow, which then undergoes synaptic binarization, production in dendrites, and weighted sum in membrane to form a spike signal in the output feature map. The DM module modifies the inputs over time by retaining the feature map from the previous time step and adding it to the current map after multiplying it by a learnable parameter \alpha. In addition, a typical deep learning architecture with eleven layers is shown, eight of which use DNSNs to form the feature extractor.

<p align="center">
<img src="images/mechanisms.png" width="85%" height="85%" />
</p>

## Software & Hardware Requirements

The implementation is based on Pytorch and the required environmental dependencies are relatively simple. Version control tool is not necessary.

All the code is easy to run directly on CPU and common Nvidia GPUs. The experiments on simple datasets can be done on CPU in proper time but the ones on more complex data is recommended to use GPU.

## Details

Detailed descriptions of each .py file about what it is and how it can do is provided as follows:

**1. DIF_cnn_mnist.py & DIF_vgg_mnist.py:**  Our model, Dendritic nonlinear spiking neural network (DN<sup>2</sup>S) working on classic benchmarks MNIST and Fashion-MNIST. It is easy to modify the code and try different VGGs and smaller model architectures.

**2. DIF_vgg_cifar.py & DIF_resnet19_cifar.py:** Our model used to solve more challenging CIFAR10 and CIFAR100 image benchmarks. Different VGG and ResNet architecture can be applied with slight modification of the source code.

**3. DIF_cnn_nmnist.py & DIF_vgg_nmnist.py:** Our model used to solve the event-based vision task Neuromorphic-MNIST with different model architecture.

**4. DIF_vgg_cifar10dvs.py & DIF_vgg_dvsGesture.py:** Our model used to solve more complex neuromorphic image tasks. Different model architectures such as VGG5, VGG11, and VGG16 can be easily constructed with the code.



