"""
对抗样本检测器构建模块
支持 Logistic Regression 和 MLP 检测器
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
import numpy as np
import joblib
from typing import Tuple, Dict


class MLPDetector(nn.Module):
    """
    基于 MLP 的对抗样本检测器
    """
    
    def __init__(self, input_dim: int, hidden_dims: list = [256, 128, 64]):
        super(MLPDetector, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # 隐藏层
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(0.3))
            prev_dim = hidden_dim
        
        # 输出层 (二分类)
        layers.append(nn.Linear(prev_dim, 2))
        
        self.network = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.network(x)


class LogisticRegressionDetector:
    """基于 Logistic Regression 的检测器"""
    
    def __init__(self, max_iter: int = 1000, random_state: int = 42):
        self.scaler = StandardScaler()
        self.model = LogisticRegression(
            max_iter=max_iter,
            random_state=random_state,
            solver='lbfgs',
            class_weight='balanced'
        )
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray):
        """训练检测器"""
        # 标准化
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        # 训练
        print("\n🔧 Training Logistic Regression detector...")
        self.model.fit(X_train_scaled, y_train)
        print("✓ Training completed")
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict(X_scaled)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        X_scaled = self.scaler.transform(X)
        return self.model.predict_proba(X_scaled)
    
    def save(self, path: str):
        """保存模型"""
        joblib.dump({'scaler': self.scaler, 'model': self.model}, path)
        print(f"✓ Detector saved to {path}")
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = joblib.load(path)
        self.scaler = checkpoint['scaler']
        self.model = checkpoint['model']
        print(f"✓ Detector loaded from {path}")


class MLPDetectorTrainer:
    """MLP 检测器训练器"""
    
    def __init__(self, input_dim: int, device: str = 'cuda'):
        self.device = device
        self.model = MLPDetector(input_dim).to(device)
        self.scaler = StandardScaler()
    
    def train(self,
              X_train: np.ndarray,
              y_train: np.ndarray,
              X_val: np.ndarray,
              y_val: np.ndarray,
              epochs: int = 50,
              batch_size: int = 128,
              lr: float = 0.001) -> Dict[str, list]:
        """
        训练 MLP 检测器
        
        Args:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征
            y_val: 验证标签
            epochs: 训练轮数
            batch_size: 批次大小
            lr: 学习率
        
        Returns:
            训练历史
        """
        # 标准化
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # 创建数据加载器
        train_dataset = TensorDataset(
            torch.FloatTensor(X_train_scaled),
            torch.LongTensor(y_train.astype(int))
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # 优化器和损失函数
        optimizer = optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        # 训练
        print(f"\n🔧 Training MLP detector for {epochs} epochs...")
        
        history = {'train_loss': [], 'train_acc': [], 'val_acc': []}
        
        for epoch in range(epochs):
            self.model.train()
            train_loss = 0.0
            correct = 0
            total = 0
            
            for features, labels in train_loader:
                features, labels = features.to(self.device), labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(features)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
            
            train_acc = 100. * correct / total
            avg_loss = train_loss / len(train_loader)
            
            # 验证
            val_acc = self._validate(X_val_scaled, y_val)
            
            history['train_loss'].append(avg_loss)
            history['train_acc'].append(train_acc)
            history['val_acc'].append(val_acc)
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f}, "
                      f"Train Acc: {train_acc:.2f}%, Val Acc: {val_acc:.2f}%")
        
        print("✓ Training completed")
        return history
    
    def _validate(self, X_val_scaled: np.ndarray, y_val: np.ndarray) -> float:
        """验证"""
        self.model.eval()
        
        with torch.no_grad():
            X_val_tensor = torch.FloatTensor(X_val_scaled).to(self.device)
            outputs = self.model(X_val_tensor)
            _, predicted = outputs.max(1)
            predicted = predicted.cpu().numpy()
        
        accuracy = 100. * accuracy_score(y_val, predicted)
        return accuracy
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """预测"""
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            outputs = self.model(X_tensor)
            _, predicted = outputs.max(1)
        
        return predicted.cpu().numpy()
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """预测概率"""
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        
        with torch.no_grad():
            X_tensor = torch.FloatTensor(X_scaled).to(self.device)
            outputs = self.model(X_tensor)
            proba = torch.softmax(outputs, dim=1)
        
        return proba.cpu().numpy()
    
    def save(self, path: str):
        """保存模型"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'scaler': self.scaler
        }, path)
        print(f"✓ MLP Detector saved to {path}")
    
    def load(self, path: str):
        """加载模型"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.scaler = checkpoint['scaler']
        print(f"✓ MLP Detector loaded from {path}")


def evaluate_detector(y_true: np.ndarray,
                       y_pred: np.ndarray,
                       y_proba: np.ndarray = None) -> Dict[str, float]:
    """
    评估检测器性能
    
    Args:
        y_true: 真实标签
        y_pred: 预测标签
        y_proba: 预测概率 (可选)
    
    Returns:
        评估指标字典
    """
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred, average='binary'),
        'recall': recall_score(y_true, y_pred, average='binary'),
        'f1_score': f1_score(y_true, y_pred, average='binary')
    }
    
    if y_proba is not None:
        # 如果提供了概率，计算 AUC
        if y_proba.ndim == 2:
            y_proba = y_proba[:, 1]  # 取正类概率
        metrics['auc'] = roc_auc_score(y_true, y_proba)
    
    return metrics


def print_evaluation_results(metrics: Dict[str, float]):
    """打印评估结果"""
    print("\n" + "="*50)
    print("📊 Detector Evaluation Results")
    print("="*50)
    print(f"Accuracy:  {metrics['accuracy']*100:.2f}%")
    print(f"Precision: {metrics['precision']*100:.2f}%")
    print(f"Recall:    {metrics['recall']*100:.2f}%")
    print(f"F1-Score:  {metrics['f1_score']*100:.2f}%")
    if 'auc' in metrics:
        print(f"AUC:       {metrics['auc']*100:.2f}%")
    print("="*50)




