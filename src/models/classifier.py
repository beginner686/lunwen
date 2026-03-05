"""
分类器模块 - ResNet18 模型
用于 CIFAR-10 分类任务
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from typing import Tuple


class ResNet18Classifier(nn.Module):
    """
    基于 ResNet18 的 CIFAR-10 分类器
    修改了第一层卷积以适应 32x32 的小图像
    """
    
    def __init__(self, num_classes: int = 10, pretrained: bool = False):
        super(ResNet18Classifier, self).__init__()
        
        # 加载 ResNet18
        self.model = models.resnet18(pretrained=pretrained)
        
        # 修改第一层卷积，适配 CIFAR-10 (32x32)
        # 原始: kernel_size=7, stride=2, padding=3
        # 修改为: kernel_size=3, stride=1, padding=1 (保持尺寸)
        self.model.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        
        # 移除 MaxPool 层（对于小图像不需要）
        self.model.maxpool = nn.Identity()
        
        # 修改全连接层
        self.model.fc = nn.Linear(self.model.fc.in_features, num_classes)
    
    def forward(self, x):
        return self.model(x)


def create_model(num_classes: int = 10, device: str = 'cuda') -> nn.Module:
    """
    创建并初始化模型
    
    Args:
        num_classes: 分类数量
        device: 计算设备
    
    Returns:
        初始化的模型
    """
    model = ResNet18Classifier(num_classes=num_classes, pretrained=False)
    model = model.to(device)
    print(f"✓ Created ResNet18 classifier for {num_classes} classes")
    return model


def train_epoch(model: nn.Module, 
                train_loader, 
                criterion, 
                optimizer,
                device: str = 'cuda') -> Tuple[float, float]:
    """
    训练一个 epoch
    
    Args:
        model: 模型
        train_loader: 训练数据加载器
        criterion: 损失函数
        optimizer: 优化器
        device: 计算设备
    
    Returns:
        (平均损失, 准确率)
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for batch_idx, (inputs, targets) in enumerate(train_loader):
        inputs, targets = inputs.to(device), targets.to(device)
        
        # 前向传播
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # 反向传播
        loss.backward()
        optimizer.step()
        
        # 统计
        running_loss += loss.item()
        _, predicted = outputs.max(1)
        total += targets.size(0)
        correct += predicted.eq(targets).sum().item()
    
    avg_loss = running_loss / len(train_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def validate(model: nn.Module,
             test_loader,
             criterion,
             device: str = 'cuda') -> Tuple[float, float]:
    """
    验证模型
    
    Args:
        model: 模型
        test_loader: 测试数据加载器
        criterion: 损失函数
        device: 计算设备
    
    Returns:
        (平均损失, 准确率)
    """
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch_idx, (inputs, targets) in enumerate(test_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            test_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
    
    avg_loss = test_loss / len(test_loader)
    accuracy = 100. * correct / total
    
    return avg_loss, accuracy


def save_model(model: nn.Module, path: str):
    """保存模型"""
    torch.save(model.state_dict(), path)
    print(f"✓ Model saved to {path}")


def load_model(path: str, num_classes: int = 10, device: str = 'cuda') -> nn.Module:
    """加载模型"""
    model = create_model(num_classes=num_classes, device=device)
    model.load_state_dict(torch.load(path, map_location=device))
    print(f"✓ Model loaded from {path}")
    return model




