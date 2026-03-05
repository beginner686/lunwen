"""
提取层特征主脚本
从正常样本和对抗样本中提取中间层特征
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import argparse
import numpy as np

from models.classifier import load_model
from models.feature_extractor import extract_adversarial_features
from utils.hooks import get_resnet_layer_names
from attacks.generate_adv import (
    generate_fgsm_examples,
    generate_pgd_examples,
    AdversarialDataset,
    evaluate_attack_success,
    save_adversarial_examples
)


def get_clean_loader(batch_size: int = 100,
                     data_dir: str = './dataset',
                     train: bool = False,
                     num_samples: int = None):
    """
    获取正常样本数据加载器
    
    Args:
        batch_size: 批次大小
        data_dir: 数据集目录
        train: 是否使用训练集
        num_samples: 限制样本数量（用于快速测试）
    
    Returns:
        DataLoader
    """
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    dataset = datasets.CIFAR10(
        root=data_dir, train=train, download=True, transform=transform
    )
    
    # 限制样本数量
    if num_samples is not None:
        indices = torch.randperm(len(dataset))[:num_samples]
        dataset = torch.utils.data.Subset(dataset, indices)
    
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )
    
    return loader


def main(args):
    """主流程"""
    
    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*70}")
    print(f"🔍 Extracting Layer Features from Clean and Adversarial Samples")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Attack type: {args.attack}")
    print(f"Model path: {args.model_path}")
    print(f"{'='*70}\n")
    
    # 加载训练好的分类模型
    print("📥 Loading trained classifier...")
    model = load_model(args.model_path, num_classes=10, device=device)
    model.eval()
    
    # 获取要提取的层名称
    layer_names = get_resnet_layer_names()
    print(f"✓ Will extract features from {len(layer_names)} layers")
    
    # 加载正常样本
    print("\n📦 Loading clean test samples...")
    clean_loader = get_clean_loader(
        batch_size=args.batch_size,
        data_dir=args.data_dir,
        train=False,
        num_samples=args.num_samples
    )
    
    # 生成对抗样本
    print(f"\n🔥 Generating {args.attack.upper()} adversarial examples...")
    
    if args.attack.lower() == 'fgsm':
        adv_data, adv_labels = generate_fgsm_examples(
            model, clean_loader, epsilon=args.epsilon, device=device
        )
    elif args.attack.lower() == 'pgd':
        adv_data, adv_labels = generate_pgd_examples(
            model, clean_loader, epsilon=args.epsilon,
            alpha=args.alpha, steps=args.steps, device=device
        )
    else:
        raise ValueError(f"Unknown attack type: {args.attack}")
    
    # 保存对抗样本（可选）
    if args.save_adv:
        adv_save_path = os.path.join(
            args.output_dir, 'data', f'{args.attack}_adversarial.pth'
        )
        os.makedirs(os.path.dirname(adv_save_path), exist_ok=True)
        save_adversarial_examples(adv_data, adv_labels, adv_save_path)
    
    # 创建对抗样本数据加载器
    adv_dataset = AdversarialDataset(adv_data, adv_labels)
    adv_loader = DataLoader(
        adv_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2
    )
    
    # 评估攻击成功率
    print("\n📊 Evaluating attack success rate...")
    clean_acc, adv_acc = evaluate_attack_success(model, clean_loader, adv_loader, device)
    print(f"   Clean Accuracy: {clean_acc:.2f}%")
    print(f"   Adversarial Accuracy: {adv_acc:.2f}%")
    print(f"   Attack Success Rate: {(clean_acc - adv_acc):.2f}%")
    
    # 提取特征
    print("\n🔍 Extracting layer features...")
    X, y = extract_adversarial_features(
        model, clean_loader, adv_loader, layer_names, device
    )
    
    print(f"\n✓ Feature extraction completed!")
    print(f"   Feature shape: {X.shape}")
    print(f"   Label distribution: Clean={np.sum(y==0)}, Adversarial={np.sum(y==1)}")
    
    # 保存特征
    feature_save_path = os.path.join(
        args.output_dir, 'data', f'features_{args.attack}.npz'
    )
    os.makedirs(os.path.dirname(feature_save_path), exist_ok=True)
    
    np.savez(
        feature_save_path,
        features=X,
        labels=y,
        layer_names=layer_names,
        attack_type=args.attack,
        clean_acc=clean_acc,
        adv_acc=adv_acc
    )
    
    print(f"\n✓ Features saved to {feature_save_path}")
    
    print("\n" + "="*70)
    print("✅ Feature Extraction Completed Successfully!")
    print("="*70 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Extract Layer Features')
    
    # 模型参数
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to trained classifier model')
    
    # 攻击参数
    parser.add_argument('--attack', type=str, default='fgsm',
                        choices=['fgsm', 'pgd'],
                        help='Attack type (default: fgsm)')
    parser.add_argument('--epsilon', type=float, default=0.03,
                        help='Perturbation epsilon (default: 0.03)')
    parser.add_argument('--alpha', type=float, default=0.007,
                        help='PGD step size (default: 0.007)')
    parser.add_argument('--steps', type=int, default=10,
                        help='PGD iteration steps (default: 10)')
    
    # 数据参数
    parser.add_argument('--batch-size', type=int, default=100,
                        help='Batch size (default: 100)')
    parser.add_argument('--data-dir', type=str, default='./dataset',
                        help='Dataset directory (default: ./dataset)')
    parser.add_argument('--num-samples', type=int, default=None,
                        help='Limit number of samples (default: None, use all)')
    
    # 输出参数
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory (default: ./results)')
    parser.add_argument('--save-adv', action='store_true',
                        help='Save adversarial examples')
    
    args = parser.parse_args()
    
    main(args)




