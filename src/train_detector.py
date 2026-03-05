"""
训练对抗样本检测器主脚本
支持 Logistic Regression 和 MLP 检测器
"""
import numpy as np
import os
import argparse
from sklearn.model_selection import train_test_split

from detector.build_detector import (
    LogisticRegressionDetector,
    MLPDetectorTrainer,
    evaluate_detector,
    print_evaluation_results
)
from utils.visualization import plot_training_history


def load_features(feature_path: str):
    """
    加载特征数据
    
    Args:
        feature_path: 特征文件路径
    
    Returns:
        (X, y, metadata)
    """
    print(f"\n📥 Loading features from {feature_path}...")
    
    data = np.load(feature_path, allow_pickle=True)
    X = data['features']
    y = data['labels']
    
    # 加载元数据
    metadata = {
        'layer_names': data['layer_names'].tolist() if 'layer_names' in data else None,
        'attack_type': str(data['attack_type']) if 'attack_type' in data else 'unknown',
        'clean_acc': float(data['clean_acc']) if 'clean_acc' in data else None,
        'adv_acc': float(data['adv_acc']) if 'adv_acc' in data else None,
    }
    
    print(f"✓ Loaded features: {X.shape}")
    print(f"   Attack type: {metadata['attack_type']}")
    print(f"   Clean samples: {np.sum(y==0)}")
    print(f"   Adversarial samples: {np.sum(y==1)}")
    
    return X, y, metadata


def train_logistic_regression(X_train, y_train, X_test, y_test, args):
    """训练 Logistic Regression 检测器"""
    
    print("\n" + "="*70)
    print("🔧 Training Logistic Regression Detector")
    print("="*70)
    
    # 创建检测器
    detector = LogisticRegressionDetector(max_iter=args.max_iter)
    
    # 训练
    detector.train(X_train, y_train)
    
    # 评估
    print("\n📊 Evaluating on test set...")
    y_pred = detector.predict(X_test)
    y_proba = detector.predict_proba(X_test)
    
    metrics = evaluate_detector(y_test, y_pred, y_proba)
    print_evaluation_results(metrics)
    
    # 保存模型
    save_path = os.path.join(args.output_dir, 'models', 'lr_detector.pkl')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    detector.save(save_path)
    
    return detector, metrics


def train_mlp(X_train, y_train, X_test, y_test, args):
    """训练 MLP 检测器"""
    
    print("\n" + "="*70)
    print("🔧 Training MLP Detector")
    print("="*70)
    
    # 划分验证集
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )
    
    print(f"Training samples: {len(X_train_split)}")
    print(f"Validation samples: {len(X_val)}")
    print(f"Test samples: {len(X_test)}")
    
    # 创建检测器
    device = 'cuda' if args.use_cuda else 'cpu'
    detector = MLPDetectorTrainer(input_dim=X_train.shape[1], device=device)
    
    # 训练
    history = detector.train(
        X_train_split, y_train_split,
        X_val, y_val,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr
    )
    
    # 绘制训练历史
    if args.plot:
        plot_path = os.path.join(args.output_dir, 'figures', 'mlp_training_history.png')
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)
        plot_training_history(history, title="MLP Detector Training", save_path=plot_path)
    
    # 评估
    print("\n📊 Evaluating on test set...")
    y_pred = detector.predict(X_test)
    y_proba = detector.predict_proba(X_test)
    
    metrics = evaluate_detector(y_test, y_pred, y_proba)
    print_evaluation_results(metrics)
    
    # 保存模型
    save_path = os.path.join(args.output_dir, 'models', 'mlp_detector.pth')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    detector.save(save_path)
    
    return detector, metrics


def main(args):
    """主训练流程"""
    
    print(f"\n{'='*70}")
    print(f"🚀 Training Adversarial Sample Detector")
    print(f"{'='*70}")
    print(f"Detector type: {args.detector}")
    print(f"Feature file: {args.feature_path}")
    print(f"{'='*70}\n")
    
    # 加载特征
    X, y, metadata = load_features(args.feature_path)
    
    # 划分训练集和测试集
    print("\n📦 Splitting dataset...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=42, stratify=y
    )
    
    print(f"✓ Train set: {len(X_train)} samples")
    print(f"✓ Test set: {len(X_test)} samples")
    
    # 训练检测器
    if args.detector == 'lr':
        detector, metrics = train_logistic_regression(X_train, y_train, X_test, y_test, args)
    elif args.detector == 'mlp':
        detector, metrics = train_mlp(X_train, y_train, X_test, y_test, args)
    elif args.detector == 'both':
        print("\n🔄 Training both detectors...\n")
        detector_lr, metrics_lr = train_logistic_regression(X_train, y_train, X_test, y_test, args)
        detector_mlp, metrics_mlp = train_mlp(X_train, y_train, X_test, y_test, args)
        
        print("\n" + "="*70)
        print("📊 Comparison of Detectors")
        print("="*70)
        print("\nLogistic Regression:")
        print_evaluation_results(metrics_lr)
        print("\nMLP:")
        print_evaluation_results(metrics_mlp)
    else:
        raise ValueError(f"Unknown detector type: {args.detector}")
    
    print("\n" + "="*70)
    print("✅ Detector Training Completed Successfully!")
    print("="*70)
    print(f"Models saved to: {os.path.join(args.output_dir, 'models')}/")
    print("="*70 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train Adversarial Sample Detector')
    
    # 数据参数
    parser.add_argument('--feature-path', type=str, required=True,
                        help='Path to extracted features (.npz file)')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set ratio (default: 0.2)')
    
    # 检测器类型
    parser.add_argument('--detector', type=str, default='lr',
                        choices=['lr', 'mlp', 'both'],
                        help='Detector type: lr (Logistic Regression), mlp (MLP), or both (default: lr)')
    
    # Logistic Regression 参数
    parser.add_argument('--max-iter', type=int, default=1000,
                        help='Max iterations for LR (default: 1000)')
    
    # MLP 参数
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs for MLP (default: 50)')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size for MLP (default: 128)')
    parser.add_argument('--lr', type=float, default=0.001,
                        help='Learning rate for MLP (default: 0.001)')
    parser.add_argument('--use-cuda', action='store_true',
                        help='Use CUDA for MLP training')
    
    # 输出参数
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory (default: ./results)')
    parser.add_argument('--plot', action='store_true',
                        help='Plot training history')
    
    args = parser.parse_args()
    
    main(args)




