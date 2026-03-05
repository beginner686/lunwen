"""
特征提取模块
从 CNN 中间层提取特征并计算统计量
"""
import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple
from tqdm import tqdm


def compute_feature_statistics(features: torch.Tensor) -> np.ndarray:
    """
    计算特征图的统计量
    
    Args:
        features: 特征张量 (batch_size, channels, height, width)
    
    Returns:
        特征统计向量 (batch_size, 4*channels)
        包括: mean, std, max, L2 norm
    """
    batch_size = features.size(0)
    features_flat = features.view(batch_size, features.size(1), -1)  # (B, C, H*W)
    
    # 计算四种统计量
    mean_feat = torch.mean(features_flat, dim=2)  # (B, C)
    std_feat = torch.std(features_flat, dim=2)     # (B, C)
    max_feat = torch.max(features_flat, dim=2)[0]  # (B, C)
    l2_feat = torch.norm(features_flat, p=2, dim=2)  # (B, C)
    
    # 拼接所有统计量
    stats = torch.cat([mean_feat, std_feat, max_feat, l2_feat], dim=1)  # (B, 4*C)
    
    return stats.cpu().numpy()


def extract_features_from_loader(model: nn.Module,
                                  data_loader,
                                  layer_names: List[str],
                                  device: str = 'cuda',
                                  desc: str = "Extracting features") -> Tuple[np.ndarray, np.ndarray]:
    """
    从数据加载器中提取所有样本的特征
    
    Args:
        model: 训练好的模型
        data_loader: 数据加载器
        layer_names: 要提取特征的层名称列表
        device: 计算设备
        desc: 进度条描述
    
    Returns:
        (特征矩阵, 标签数组)
        特征矩阵: (num_samples, total_feature_dim)
    """
    from utils.hooks import FeatureHook
    
    model.eval()
    hook = FeatureHook()
    hook.register_hooks(model, layer_names)
    
    all_features = []
    all_labels = []
    
    with torch.no_grad():
        for inputs, labels in tqdm(data_loader, desc=desc):
            inputs = inputs.to(device)
            
            # 前向传播（触发 hooks）
            _ = model(inputs)
            
            # 获取所有层的特征
            layer_features = hook.get_features()
            
            # 对每一层计算统计量并拼接
            batch_stats = []
            for layer_name in layer_names:
                if layer_name in layer_features:
                    feat = layer_features[layer_name]
                    stats = compute_feature_statistics(feat)
                    batch_stats.append(stats)
            
            # 拼接所有层的统计量
            if len(batch_stats) > 0:
                batch_stats = np.concatenate(batch_stats, axis=1)  # (batch_size, total_dim)
                all_features.append(batch_stats)
                all_labels.append(labels.numpy())
    
    hook.clear_hooks()
    
    # 合并所有批次
    if len(all_features) == 0:
        raise ValueError("No features were extracted! Please check layer names.")
    
    features_matrix = np.concatenate(all_features, axis=0)
    labels_array = np.concatenate(all_labels, axis=0)
    
    print(f"✓ Extracted features shape: {features_matrix.shape}")
    
    return features_matrix, labels_array


def extract_adversarial_features(model: nn.Module,
                                  clean_loader,
                                  adv_loader,
                                  layer_names: List[str],
                                  device: str = 'cuda') -> Tuple[np.ndarray, np.ndarray]:
    """
    提取正常样本和对抗样本的特征，用于训练检测器
    
    Args:
        model: 训练好的分类模型
        clean_loader: 正常样本数据加载器
        adv_loader: 对抗样本数据加载器
        layer_names: 层名称列表
        device: 计算设备
    
    Returns:
        (特征矩阵, 标签数组)
        标签: 0 = 正常样本, 1 = 对抗样本
    """
    # 提取正常样本特征
    clean_features, _ = extract_features_from_loader(
        model, clean_loader, layer_names, device, 
        desc="Extracting clean features"
    )
    clean_labels = np.zeros(len(clean_features))  # 标签 0
    
    # 提取对抗样本特征
    adv_features, _ = extract_features_from_loader(
        model, adv_loader, layer_names, device,
        desc="Extracting adversarial features"
    )
    adv_labels = np.ones(len(adv_features))  # 标签 1
    
    # 合并
    X = np.vstack([clean_features, adv_features])
    y = np.concatenate([clean_labels, adv_labels])
    
    print(f"✓ Total samples: {len(X)} (Clean: {len(clean_features)}, Adv: {len(adv_features)})")
    
    return X, y


class FeatureExtractorModel:
    """特征提取器的封装类"""
    
    def __init__(self, model: nn.Module, layer_names: List[str], device: str = 'cuda'):
        self.model = model
        self.layer_names = layer_names
        self.device = device
        self.model.eval()
    
    def extract(self, data_loader) -> Tuple[np.ndarray, np.ndarray]:
        """提取特征"""
        return extract_features_from_loader(
            self.model, data_loader, self.layer_names, self.device
        )
    
    def extract_batch(self, inputs: torch.Tensor) -> np.ndarray:
        """提取单个批次的特征"""
        from utils.hooks import FeatureHook
        
        hook = FeatureHook()
        hook.register_hooks(self.model, self.layer_names)
        
        with torch.no_grad():
            inputs = inputs.to(self.device)
            _ = self.model(inputs)
            layer_features = hook.get_features()
        
        # 计算统计量
        batch_stats = []
        for layer_name in self.layer_names:
            if layer_name in layer_features:
                feat = layer_features[layer_name]
                stats = compute_feature_statistics(feat)
                batch_stats.append(stats)
        
        hook.clear_hooks()
        
        return np.concatenate(batch_stats, axis=1)

