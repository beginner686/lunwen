"""
配置文件 - 项目默认配置参数
"""
import torch

# 设备配置
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# 数据集配置
DATASET_NAME = 'CIFAR-10'
NUM_CLASSES = 10
IMAGE_SIZE = 32
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)

# 类别名称
CIFAR10_CLASSES = [
    'airplane', 'automobile', 'bird', 'cat', 'deer',
    'dog', 'frog', 'horse', 'ship', 'truck'
]

# 路径配置
DATA_DIR = './dataset'
RESULTS_DIR = './results'
MODELS_DIR = './results/models'
FIGURES_DIR = './results/figures'
DATA_SAVE_DIR = './results/data'

# 分类器训练配置
CLASSIFIER_CONFIG = {
    'epochs': 50,
    'batch_size': 128,
    'lr': 0.1,
    'momentum': 0.9,
    'weight_decay': 5e-4,
    'num_workers': 2,
}

# 对抗攻击配置
ATTACK_CONFIG = {
    'fgsm': {
        'epsilon': 0.03,
    },
    'pgd': {
        'epsilon': 0.03,
        'alpha': 0.007,
        'steps': 10,
    }
}

# ResNet18 层名称（用于特征提取）
RESNET18_LAYER_NAMES = [
    'layer1.0.conv1',
    'layer1.1.conv2',
    'layer2.0.conv1',
    'layer2.1.conv2',
    'layer3.0.conv1',
    'layer3.1.conv2',
    'layer4.0.conv1',
    'layer4.1.conv2',
]

# 检测器配置
DETECTOR_CONFIG = {
    'lr': {
        'max_iter': 1000,
        'solver': 'lbfgs',
    },
    'mlp': {
        'hidden_dims': [256, 128, 64],
        'epochs': 50,
        'batch_size': 128,
        'lr': 0.001,
        'dropout': 0.3,
    }
}

# 可视化配置
VIS_CONFIG = {
    'tsne': {
        'n_components': 2,
        'perplexity': 30,
        'n_iter': 1000,
        'random_state': 42,
        'max_samples': 5000,  # 最大可视化样本数
    },
    'figure_dpi': 300,
    'figure_format': 'png',
}

# 随机种子
RANDOM_SEED = 42

# 打印配置信息
def print_config():
    """打印配置信息"""
    print("\n" + "="*70)
    print("⚙️  System Configuration")
    print("="*70)
    print(f"Device: {DEVICE}")
    print(f"Dataset: {DATASET_NAME}")
    print(f"Number of classes: {NUM_CLASSES}")
    print(f"Data directory: {DATA_DIR}")
    print(f"Results directory: {RESULTS_DIR}")
    print("="*70 + "\n")


if __name__ == '__main__':
    print_config()




