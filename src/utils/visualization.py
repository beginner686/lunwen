"""
可视化工具模块
包括 t-SNE 降维可视化、混淆矩阵等
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.metrics import confusion_matrix, roc_curve, auc
from typing import Tuple, List
import os


def plot_tsne(features: np.ndarray,
              labels: np.ndarray,
              title: str = "t-SNE Visualization",
              save_path: str = None,
              label_names: List[str] = None):
    """
    使用 t-SNE 可视化高维特征
    
    Args:
        features: 特征矩阵 (n_samples, n_features)
        labels: 标签数组 (n_samples,)
        title: 图表标题
        save_path: 保存路径
        label_names: 标签名称列表
    """
    print(f"\n📊 Computing t-SNE (this may take a while)...")
    
    # 如果样本太多，采样以加速
    max_samples = 5000
    if len(features) > max_samples:
        indices = np.random.choice(len(features), max_samples, replace=False)
        features = features[indices]
        labels = labels[indices]
        print(f"   Sampled {max_samples} points for visualization")
    
    # t-SNE 降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, n_iter=1000)
    features_2d = tsne.fit_transform(features)
    
    # 绘图
    plt.figure(figsize=(10, 8))
    
    unique_labels = np.unique(labels)
    colors = plt.cm.Set1(np.linspace(0, 1, len(unique_labels)))
    
    for i, label in enumerate(unique_labels):
        mask = labels == label
        label_name = label_names[int(label)] if label_names else f"Class {int(label)}"
        plt.scatter(features_2d[mask, 0], features_2d[mask, 1],
                   c=[colors[i]], label=label_name, alpha=0.6, s=20)
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('t-SNE Component 1', fontsize=12)
    plt.ylabel('t-SNE Component 2', fontsize=12)
    plt.legend(loc='best', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ t-SNE plot saved to {save_path}")
    
    plt.show()
    plt.close()


def plot_confusion_matrix(y_true: np.ndarray,
                          y_pred: np.ndarray,
                          classes: List[str] = None,
                          title: str = "Confusion Matrix",
                          save_path: str = None):
    """
    绘制混淆矩阵
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        classes: 类别名称列表
        title: 图表标题
        save_path: 保存路径
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    
    if classes is None:
        classes = [f"Class {i}" for i in range(len(cm))]
    
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Count'})
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix saved to {save_path}")
    
    plt.show()
    plt.close()


def plot_roc_curve(y_true: np.ndarray,
                   y_proba: np.ndarray,
                   title: str = "ROC Curve",
                   save_path: str = None):
    """
    绘制 ROC 曲线
    
    Args:
        y_true: 真实标签
        y_proba: 预测概率 (正类)
        title: 图表标题
        save_path: 保存路径
    """
    # 如果是二维概率数组，取正类概率
    if y_proba.ndim == 2:
        y_proba = y_proba[:, 1]
    
    fpr, tpr, thresholds = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2,
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--',
             label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(title, fontsize=16, fontweight='bold')
    plt.legend(loc='lower right', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ ROC curve saved to {save_path}")
    
    plt.show()
    plt.close()


def plot_training_history(history: dict,
                          title: str = "Training History",
                          save_path: str = None):
    """
    绘制训练历史
    
    Args:
        history: 训练历史字典
        title: 图表标题
        save_path: 保存路径
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # 损失曲线
    if 'train_loss' in history:
        axes[0].plot(history['train_loss'], label='Train Loss', linewidth=2)
        if 'val_loss' in history:
            axes[0].plot(history['val_loss'], label='Val Loss', linewidth=2)
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Loss', fontsize=12)
        axes[0].set_title('Training Loss', fontsize=14, fontweight='bold')
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
    
    # 准确率曲线
    if 'train_acc' in history:
        axes[1].plot(history['train_acc'], label='Train Acc', linewidth=2)
        if 'val_acc' in history:
            axes[1].plot(history['val_acc'], label='Val Acc', linewidth=2)
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Accuracy (%)', fontsize=12)
        axes[1].set_title('Training Accuracy', fontsize=14, fontweight='bold')
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
    
    plt.suptitle(title, fontsize=16, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Training history plot saved to {save_path}")
    
    plt.show()
    plt.close()


def plot_sample_comparison(clean_images: np.ndarray,
                           adv_images: np.ndarray,
                           predictions_clean: List[int] = None,
                           predictions_adv: List[int] = None,
                           num_samples: int = 5,
                           class_names: List[str] = None,
                           save_path: str = None):
    """
    对比显示正常样本和对抗样本
    
    Args:
        clean_images: 正常图像 (N, C, H, W) 或 (N, H, W, C)
        adv_images: 对抗图像
        predictions_clean: 正常图像的预测结果
        predictions_adv: 对抗图像的预测结果
        num_samples: 显示样本数量
        class_names: 类别名称列表
        save_path: 保存路径
    """
    num_samples = min(num_samples, len(clean_images))
    
    fig, axes = plt.subplots(3, num_samples, figsize=(3*num_samples, 9))
    
    for i in range(num_samples):
        # 转换图像格式 (C, H, W) -> (H, W, C)
        if clean_images[i].shape[0] == 3:
            clean_img = np.transpose(clean_images[i], (1, 2, 0))
            adv_img = np.transpose(adv_images[i], (1, 2, 0))
        else:
            clean_img = clean_images[i]
            adv_img = adv_images[i]
        
        # 归一化到 [0, 1]
        clean_img = np.clip(clean_img, 0, 1)
        adv_img = np.clip(adv_img, 0, 1)
        
        # 计算扰动并放大可视化
        perturbation = np.abs(adv_img - clean_img)
        perturbation = perturbation / (perturbation.max() + 1e-8)  # 归一化
        
        # 正常图像
        axes[0, i].imshow(clean_img)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Clean Images', fontsize=12, fontweight='bold')
        if predictions_clean is not None:
            pred = class_names[predictions_clean[i]] if class_names else f"Pred: {predictions_clean[i]}"
            axes[0, i].text(0.5, -0.1, pred, ha='center', transform=axes[0, i].transAxes, fontsize=10)
        
        # 对抗图像
        axes[1, i].imshow(adv_img)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Adversarial Images', fontsize=12, fontweight='bold')
        if predictions_adv is not None:
            pred = class_names[predictions_adv[i]] if class_names else f"Pred: {predictions_adv[i]}"
            axes[1, i].text(0.5, -0.1, pred, ha='center', transform=axes[1, i].transAxes, fontsize=10)
        
        # 扰动可视化
        axes[2, i].imshow(perturbation, cmap='hot')
        axes[2, i].axis('off')
        if i == 0:
            axes[2, i].set_title('Perturbation (amplified)', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Sample comparison saved to {save_path}")
    
    plt.show()
    plt.close()


def create_results_directory(base_dir: str = "results") -> dict:
    """
    创建结果保存目录结构
    
    Args:
        base_dir: 基础目录
    
    Returns:
        目录路径字典
    """
    dirs = {
        'base': base_dir,
        'models': os.path.join(base_dir, 'models'),
        'figures': os.path.join(base_dir, 'figures'),
        'data': os.path.join(base_dir, 'data')
    }
    
    for path in dirs.values():
        os.makedirs(path, exist_ok=True)
    
    print(f"✓ Created results directories in {base_dir}/")
    
    return dirs




