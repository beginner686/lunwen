"""
对抗样本生成模块
支持 FGSM 和 PGD 攻击
"""
import torch
import torch.nn as nn
import torchattacks
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List
import numpy as np
from tqdm import tqdm


class AdversarialDataset(Dataset):
    """对抗样本数据集"""
    
    def __init__(self, data: torch.Tensor, labels: torch.Tensor):
        self.data = data
        self.labels = labels
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx], self.labels[idx]


def generate_fgsm_examples(model: nn.Module,
                           data_loader,
                           epsilon: float = 0.03,
                           device: str = 'cuda') -> Tuple[torch.Tensor, torch.Tensor]:
    """
    使用 FGSM (Fast Gradient Sign Method) 生成对抗样本
    
    Args:
        model: 目标模型
        data_loader: 数据加载器
        epsilon: 扰动幅度 (默认 0.03)
        device: 计算设备
    
    Returns:
        (对抗样本张量, 标签张量)
    """
    model.eval()
    
    # 创建 FGSM 攻击
    attack = torchattacks.FGSM(model, eps=epsilon)
    
    adv_samples = []
    labels_list = []
    
    print(f"\n🔥 Generating FGSM adversarial examples (eps={epsilon})...")
    
    for images, labels in tqdm(data_loader, desc="FGSM Attack"):
        images, labels = images.to(device), labels.to(device)
        
        # 生成对抗样本
        adv_images = attack(images, labels)
        
        adv_samples.append(adv_images.cpu())
        labels_list.append(labels.cpu())
    
    adv_data = torch.cat(adv_samples, dim=0)
    adv_labels = torch.cat(labels_list, dim=0)
    
    print(f"✓ Generated {len(adv_data)} FGSM adversarial examples")
    
    return adv_data, adv_labels


def generate_pgd_examples(model: nn.Module,
                          data_loader,
                          epsilon: float = 0.03,
                          alpha: float = 0.007,
                          steps: int = 10,
                          device: str = 'cuda') -> Tuple[torch.Tensor, torch.Tensor]:
    """
    使用 PGD (Projected Gradient Descent) 生成对抗样本
    
    Args:
        model: 目标模型
        data_loader: 数据加载器
        epsilon: 最大扰动幅度
        alpha: 步长
        steps: 迭代步数
        device: 计算设备
    
    Returns:
        (对抗样本张量, 标签张量)
    """
    model.eval()
    
    # 创建 PGD 攻击
    attack = torchattacks.PGD(model, eps=epsilon, alpha=alpha, steps=steps)
    
    adv_samples = []
    labels_list = []
    
    print(f"\n🔥 Generating PGD adversarial examples (eps={epsilon}, steps={steps})...")
    
    for images, labels in tqdm(data_loader, desc="PGD Attack"):
        images, labels = images.to(device), labels.to(device)
        
        # 生成对抗样本
        adv_images = attack(images, labels)
        
        adv_samples.append(adv_images.cpu())
        labels_list.append(labels.cpu())
    
    adv_data = torch.cat(adv_samples, dim=0)
    adv_labels = torch.cat(labels_list, dim=0)
    
    print(f"✓ Generated {len(adv_data)} PGD adversarial examples")
    
    return adv_data, adv_labels


def evaluate_attack_success(model: nn.Module,
                            clean_loader,
                            adv_loader,
                            device: str = 'cuda') -> Tuple[float, float]:
    """
    评估攻击成功率
    
    Args:
        model: 目标模型
        clean_loader: 正常样本加载器
        adv_loader: 对抗样本加载器
        device: 计算设备
    
    Returns:
        (正常样本准确率, 对抗样本准确率)
    """
    model.eval()
    
    # 评估正常样本
    correct_clean = 0
    total_clean = 0
    
    with torch.no_grad():
        for images, labels in clean_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total_clean += labels.size(0)
            correct_clean += predicted.eq(labels).sum().item()
    
    clean_acc = 100. * correct_clean / total_clean
    
    # 评估对抗样本
    correct_adv = 0
    total_adv = 0
    
    with torch.no_grad():
        for images, labels in adv_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total_adv += labels.size(0)
            correct_adv += predicted.eq(labels).sum().item()
    
    adv_acc = 100. * correct_adv / total_adv
    
    return clean_acc, adv_acc


def save_adversarial_examples(adv_data: torch.Tensor,
                               adv_labels: torch.Tensor,
                               save_path: str):
    """保存对抗样本"""
    torch.save({
        'data': adv_data,
        'labels': adv_labels
    }, save_path)
    print(f"✓ Adversarial examples saved to {save_path}")


def load_adversarial_examples(load_path: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """加载对抗样本"""
    checkpoint = torch.load(load_path)
    print(f"✓ Adversarial examples loaded from {load_path}")
    return checkpoint['data'], checkpoint['labels']


def create_mixed_attack_dataset(model: nn.Module,
                                data_loader,
                                attack_types: List[str] = ['fgsm', 'pgd'],
                                device: str = 'cuda') -> Tuple[torch.Tensor, torch.Tensor]:
    """
    创建混合攻击数据集（包含多种攻击方法）
    
    Args:
        model: 目标模型
        data_loader: 数据加载器
        attack_types: 攻击类型列表
        device: 计算设备
    
    Returns:
        (对抗样本张量, 标签张量)
    """
    all_adv_samples = []
    all_labels = []
    
    for attack_type in attack_types:
        if attack_type.lower() == 'fgsm':
            adv_data, labels = generate_fgsm_examples(model, data_loader, device=device)
        elif attack_type.lower() == 'pgd':
            adv_data, labels = generate_pgd_examples(model, data_loader, device=device)
        else:
            print(f"⚠ Unknown attack type: {attack_type}")
            continue
        
        all_adv_samples.append(adv_data)
        all_labels.append(labels)
    
    # 合并所有攻击样本
    mixed_adv_data = torch.cat(all_adv_samples, dim=0)
    mixed_labels = torch.cat(all_labels, dim=0)
    
    print(f"✓ Created mixed attack dataset with {len(mixed_adv_data)} samples")
    
    return mixed_adv_data, mixed_labels




