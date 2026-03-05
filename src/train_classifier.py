"""
训练 CIFAR-10 分类器主脚本
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import os
import argparse
from tqdm import tqdm

from models.classifier import create_model, train_epoch, validate, save_model
from utils.visualization import create_results_directory


def get_cifar10_loaders(batch_size: int = 128, data_dir: str = './dataset'):
    """
    获取 CIFAR-10 数据加载器
    
    Args:
        batch_size: 批次大小
        data_dir: 数据集目录
    
    Returns:
        (train_loader, test_loader)
    """
    # 数据增强
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])
    
    # 加载数据集
    train_dataset = datasets.CIFAR10(
        root=data_dir, train=True, download=True, transform=transform_train
    )
    
    test_dataset = datasets.CIFAR10(
        root=data_dir, train=False, download=True, transform=transform_test
    )
    
    # 创建数据加载器
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=2
    )
    
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, num_workers=2
    )
    
    print(f"✓ Loaded CIFAR-10 dataset")
    print(f"   Training samples: {len(train_dataset)}")
    print(f"   Test samples: {len(test_dataset)}")
    
    return train_loader, test_loader


def main(args):
    """主训练流程"""
    
    # 设置设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n{'='*60}")
    print(f"🚀 Training ResNet18 Classifier on CIFAR-10")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Epochs: {args.epochs}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"{'='*60}\n")
    
    # 创建结果目录
    results_dirs = create_results_directory(args.output_dir)
    
    # 加载数据
    train_loader, test_loader = get_cifar10_loaders(
        batch_size=args.batch_size,
        data_dir=args.data_dir
    )
    
    # 创建模型
    model = create_model(num_classes=10, device=device)
    
    # 损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=0.9,
        weight_decay=5e-4
    )
    
    # 学习率调度器
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    
    # 训练
    print("\n" + "="*60)
    print("🔧 Starting Training...")
    print("="*60 + "\n")
    
    best_acc = 0.0
    history = {'train_loss': [], 'train_acc': [], 'test_loss': [], 'test_acc': []}
    
    for epoch in range(args.epochs):
        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print("-" * 60)
        
        # 训练
        train_loss, train_acc = train_epoch(
            model, train_loader, criterion, optimizer, device
        )
        
        # 验证
        test_loss, test_acc = validate(
            model, test_loader, criterion, device
        )
        
        # 更新学习率
        scheduler.step()
        
        # 记录历史
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_loss'].append(test_loss)
        history['test_acc'].append(test_acc)
        
        # 打印结果
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"Test Loss:  {test_loss:.4f} | Test Acc:  {test_acc:.2f}%")
        print(f"LR: {scheduler.get_last_lr()[0]:.6f}")
        
        # 保存最佳模型
        if test_acc > best_acc:
            best_acc = test_acc
            save_path = os.path.join(results_dirs['models'], 'best_classifier.pth')
            save_model(model, save_path)
            print(f"✓ Best model saved! (Test Acc: {best_acc:.2f}%)")
    
    # 保存最终模型
    final_save_path = os.path.join(results_dirs['models'], 'final_classifier.pth')
    save_model(model, final_save_path)
    
    # 打印最终结果
    print("\n" + "="*60)
    print("✅ Training Completed!")
    print("="*60)
    print(f"Best Test Accuracy: {best_acc:.2f}%")
    print(f"Final Test Accuracy: {test_acc:.2f}%")
    print(f"Model saved to: {results_dirs['models']}/")
    print("="*60 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train CIFAR-10 Classifier')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size (default: 128)')
    parser.add_argument('--lr', type=float, default=0.1,
                        help='Learning rate (default: 0.1)')
    
    # 数据和输出路径
    parser.add_argument('--data-dir', type=str, default='./dataset',
                        help='Dataset directory (default: ./dataset)')
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory (default: ./results)')
    
    args = parser.parse_args()
    
    main(args)




