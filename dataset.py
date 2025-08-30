import os
import numpy as np
from torchvision import datasets, transforms
import pickle
import shutil
import urllib.request
import tarfile
from PIL import Image
import torch

def download_cifar10(data_dir="/home/huangtu/BWL/dataset/cifar10"):
    """
    下载CIFAR-10数据集并保存为项目所需的格式
    """
    print("开始下载CIFAR-10数据集...")
    
    # 确保目标目录存在
    os.makedirs(data_dir, exist_ok=True)
    
    # 定义数据转换
    transform = transforms.ToTensor()
    
    # 下载训练数据集
    train_dataset = datasets.CIFAR10(root="./dataset_temp", train=True, download=True, transform=transform)
    test_dataset = datasets.CIFAR10(root="./dataset_temp", train=False, download=True, transform=transform)
    
    # 提取训练数据
    train_data = np.array([item[0].numpy() for item in train_dataset])
    train_labels = np.array([item[1] for item in train_dataset])
    
    # 将数据从(N, C, H, W) 转换为 (N, C*H*W) 格式
    train_data = (train_data * 255).astype(np.uint8)  # 转换回0-255范围
    train_data = train_data.reshape(train_data.shape[0], -1)
    
    # 按照batch分割训练数据 (每batch 10000个样本)
    num_batches = 5
    batch_size = len(train_data) // num_batches
    
    for i in range(num_batches):
        start_idx = i * batch_size
        end_idx = (i + 1) * batch_size
        
        batch_data = train_data[start_idx:end_idx]
        batch_labels = train_labels[start_idx:end_idx]
        
        # 创建batch字典
        batch_dict = {
            b'data': batch_data,
            b'labels': batch_labels.tolist(),
            b'batch_label': f'training batch {i+1} of {num_batches}'
        }
        
        # 保存batch文件
        batch_file = os.path.join(data_dir, f'data_batch_{i+1}')
        with open(batch_file, 'wb') as f:
            pickle.dump(batch_dict, f)
    
    # 处理测试数据
    test_data = np.array([item[0].numpy() for item in test_dataset])
    test_labels = np.array([item[1] for item in test_dataset])
    
    # 转换格式
    test_data = (test_data * 255).astype(np.uint8)  # 转换回0-255范围
    test_data = test_data.reshape(test_data.shape[0], -1)
    
    # 创建测试batch字典
    test_dict = {
        b'data': test_data,
        b'labels': test_labels.tolist(),
        b'batch_label': 'testing batch 1 of 1'
    }
    
    # 保存测试batch文件
    test_file = os.path.join(data_dir, 'test_batch')
    with open(test_file, 'wb') as f:
        pickle.dump(test_dict, f)
    
    print(f"CIFAR-10数据集已成功下载并保存到 {data_dir}")

def download_mnist(data_dir="/home/huangtu/BWL/dataset/mnist"):
    """
    下载MNIST数据集并保存为项目所需的格式
    """
    print("开始下载MNIST数据集...")
    os.makedirs(data_dir, exist_ok=True)
    
    # 下载MNIST数据集
    train_dataset = datasets.MNIST(root="./dataset_temp", train=True, download=True)
    test_dataset = datasets.MNIST(root="./dataset_temp", train=False, download=True)
    
    # 提取训练数据
    train_images = train_dataset.data.numpy()  # (60000, 28, 28)
    train_labels = train_dataset.targets.numpy()  # (60000,)
    
    # 提取测试数据
    test_images = test_dataset.data.numpy()  # (10000, 28, 28)
    test_labels = test_dataset.targets.numpy()  # (10000,)
    
    # 保存训练数据
    with open(os.path.join(data_dir, 'train-images-idx3-ubyte'), 'wb') as f:
        # 写入文件头
        f.write(b'\x00\x00\x08\x03')  # magic number
        f.write((60000).to_bytes(4, byteorder='big'))  # number of images
        f.write((28).to_bytes(4, byteorder='big'))     # rows
        f.write((28).to_bytes(4, byteorder='big'))     # cols
        # 写入数据
        f.write(train_images.tobytes())
    
    with open(os.path.join(data_dir, 'train-labels-idx1-ubyte'), 'wb') as f:
        # 写入文件头
        f.write(b'\x00\x00\x08\x01')  # magic number
        f.write((60000).to_bytes(4, byteorder='big'))  # number of labels
        # 写入数据
        f.write(train_labels.tobytes())
    
    # 保存测试数据
    with open(os.path.join(data_dir, 't10k-images-idx3-ubyte'), 'wb') as f:
        # 写入文件头
        f.write(b'\x00\x00\x08\x03')  # magic number
        f.write((10000).to_bytes(4, byteorder='big'))  # number of images
        f.write((28).to_bytes(4, byteorder='big'))     # rows
        f.write((28).to_bytes(4, byteorder='big'))     # cols
        # 写入数据
        f.write(test_images.tobytes())
    
    with open(os.path.join(data_dir, 't10k-labels-idx1-ubyte'), 'wb') as f:
        # 写入文件头
        f.write(b'\x00\x00\x08\x01')  # magic number
        f.write((10000).to_bytes(4, byteorder='big'))  # number of labels
        # 写入数据
        f.write(test_labels.tobytes())
    
    print(f"MNIST数据集已成功下载并保存到 {data_dir}")

def download_fashion_mnist(data_dir="/home/huangtu/BWL/dataset/fmnist"):
    """
    下载Fashion-MNIST数据集并保存为项目所需的格式
    """
    print("开始下载Fashion-MNIST数据集...")
    os.makedirs(data_dir, exist_ok=True)
    
    # 下载Fashion-MNIST数据集
    train_dataset = datasets.FashionMNIST(root="./dataset_temp", train=True, download=True)
    test_dataset = datasets.FashionMNIST(root="./dataset_temp", train=False, download=True)
    
    # 提取训练数据
    train_images = train_dataset.data.numpy()  # (60000, 28, 28)
    train_labels = train_dataset.targets.numpy()  # (60000,)
    
    # 提取测试数据
    test_images = test_dataset.data.numpy()  # (10000, 28, 28)
    test_labels = test_dataset.targets.numpy()  # (10000,)
    
    # 保存训练数据
    with open(os.path.join(data_dir, 'train-images-idx3-ubyte'), 'wb') as f:
        # 写入文件头
        f.write(b'\x00\x00\x08\x03')  # magic number
        f.write((60000).to_bytes(4, byteorder='big'))  # number of images
        f.write((28).to_bytes(4, byteorder='big'))     # rows
        f.write((28).to_bytes(4, byteorder='big'))     # cols
        # 写入数据
        f.write(train_images.tobytes())
    
    with open(os.path.join(data_dir, 'train-labels-idx1-ubyte'), 'wb') as f:
        # 写入文件头
        f.write(b'\x00\x00\x08\x01')  # magic number
        f.write((60000).to_bytes(4, byteorder='big'))  # number of labels
        # 写入数据
        f.write(train_labels.tobytes())
    
    # 保存测试数据
    with open(os.path.join(data_dir, 't10k-images-idx3-ubyte'), 'wb') as f:
        # 写入文件头
        f.write(b'\x00\x00\x08\x03')  # magic number
        f.write((10000).to_bytes(4, byteorder='big'))  # number of images
        f.write((28).to_bytes(4, byteorder='big'))     # rows
        f.write((28).to_bytes(4, byteorder='big'))     # cols
        # 写入数据
        f.write(test_images.tobytes())
    
    with open(os.path.join(data_dir, 't10k-labels-idx1-ubyte'), 'wb') as f:
        # 写入文件头
        f.write(b'\x00\x00\x08\x01')  # magic number
        f.write((10000).to_bytes(4, byteorder='big'))  # number of labels
        # 写入数据
        f.write(test_labels.tobytes())
    
    print(f"Fashion-MNIST数据集已成功下载并保存到 {data_dir}")

def download_cinic10(data_dir="/home/huangtu/BWL/dataset/cinic10"):
    """
    下载并准备CINIC-10数据集
    """
    print("开始下载CINIC-10数据集...")
    # CINIC-10需要手动下载，这里提供说明
    print("CINIC-10数据集需要手动下载，因为它不是标准的torchvision数据集:")
    print("1. 访问 https://github.com/BayesWatch/cinic-10")
    print("2. 下载数据集并解压到 /home/huangtu/BWL/dataset/cinic10/")
    print("3. 或者使用以下命令下载:")
    print("   wget https://datashare.is.ed.ac.uk/bitstream/handle/10283/3192/CINIC-10.tar.gz")
    print("   tar -xzf CINIC-10.tar.gz -C /home/huangtu/BWL/dataset/cinic10/")
    print("4. 确保目录结构为:")
    print("   /home/huangtu/BWL/dataset/cinic10/train/*")
    print("   /home/huangtu/BWL/dataset/cinic10/test/*")
    print("   /home/huangtu/BWL/dataset/cinic10/valid/*")

def create_cinic10_parquet(data_dir="/home/huangtu/BWL/dataset/cinic10/data"):
    """
    创建CINIC-10的parquet格式文件（项目中使用的格式）
    """
    print("正在创建CINIC-10的parquet格式文件...")
    os.makedirs(data_dir, exist_ok=True)
    
    # 创建示例parquet文件的说明
    print("为了创建parquet格式的CINIC-10数据集，需要执行以下步骤:")
    print("1. 从原始CINIC-10数据集加载图像")
    print("2. 将图像转换为字节数组")
    print("3. 创建包含'image'和'label'列的DataFrame")
    print("4. 保存为parquet格式")
    print("\n由于这需要大量处理时间和存储空间，建议参考项目文档或使用已提供的parquet文件。")

if __name__ == "__main__":
    print("开始下载数据集...")
    download_cifar10()
    download_mnist()
    download_fashion_mnist()
    #download_cinic10()
    #create_cinic10_parquet()
    print("数据集下载完成!")
    print("\n注意:")
    print("1. CIFAR-10、MNIST和Fashion-MNIST已自动下载并转换为项目所需格式")
    print("2. CINIC-10需要手动下载，说明如上所示")
    print("3. 现在可以运行你的项目了")