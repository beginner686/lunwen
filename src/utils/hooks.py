"""
Forward Hook 工具模块
用于在 PyTorch 模型的中间层提取特征
"""
import torch
import torch.nn as nn
from typing import Dict, List


class FeatureHook:
    """用于提取神经网络中间层特征的 Hook 类"""
    
    def __init__(self):
        self.features = {}
        self.handles = []
    
    def hook_fn(self, name):
        """创建一个 hook 函数，用于捕获指定层的输出"""
        def hook(module, input, output):
            # 将输出张量分离并克隆，避免计算图影响
            self.features[name] = output.detach().clone()
        return hook
    
    def register_hooks(self, model: nn.Module, layer_names: List[str]):
        """
        为模型的指定层注册 forward hook
        
        Args:
            model: PyTorch 模型
            layer_names: 需要提取特征的层名称列表
        """
        self.clear_hooks()
        self.features = {}
        
        for name, module in model.named_modules():
            if name in layer_names:
                handle = module.register_forward_hook(self.hook_fn(name))
                self.handles.append(handle)
                print(f"✓ Registered hook for layer: {name}")
    
    def clear_hooks(self):
        """清除所有已注册的 hook"""
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.features = {}
    
    def get_features(self) -> Dict[str, torch.Tensor]:
        """获取捕获的特征字典"""
        return self.features
    
    def __del__(self):
        """析构函数，确保清除所有 hook"""
        self.clear_hooks()


def get_resnet_layer_names() -> List[str]:
    """
    获取 ResNet18 的关键层名称
    
    Returns:
        ResNet18 中用于特征提取的层名称列表
    """
    # 因为我们的模型是 ResNet18Classifier，内部有 self.model，所以层名称需要加上 'model.' 前缀
    layer_names = [
        'model.layer1.0.conv1',  # 第一个残差块的第一层卷积
        'model.layer1.1.conv2',  # 第一个残差块的第二层卷积
        'model.layer2.0.conv1',  # 第二个残差块
        'model.layer2.1.conv2',
        'model.layer3.0.conv1',  # 第三个残差块
        'model.layer3.1.conv2',
        'model.layer4.0.conv1',  # 第四个残差块
        'model.layer4.1.conv2',
    ]
    return layer_names


def extract_layer_features_batch(model: nn.Module, 
                                   data: torch.Tensor,
                                   layer_names: List[str],
                                   device: str = 'cuda') -> Dict[str, torch.Tensor]:
    """
    从模型中提取一批数据的层特征
    
    Args:
        model: PyTorch 模型
        data: 输入数据批次 (batch_size, C, H, W)
        layer_names: 层名称列表
        device: 计算设备
    
    Returns:
        特征字典 {layer_name: features}
    """
    model.eval()
    hook = FeatureHook()
    hook.register_hooks(model, layer_names)
    
    with torch.no_grad():
        data = data.to(device)
        _ = model(data)
    
    features = hook.get_features()
    hook.clear_hooks()
    
    return features

