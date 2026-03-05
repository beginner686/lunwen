"""
评估对抗样本检测器主脚本
可视化检测结果并生成完整报告
"""
import numpy as np
import torch
import os
import argparse
from sklearn.model_selection import train_test_split

from detector.build_detector import (
    LogisticRegressionDetector,
    MLPDetectorTrainer,
    evaluate_detector,
    print_evaluation_results
)
from utils.visualization import (
    plot_tsne,
    plot_confusion_matrix,
    plot_roc_curve
)


def load_features(feature_path: str):
    """加载特征数据"""
    print(f"\n📥 Loading features from {feature_path}...")
    
    data = np.load(feature_path, allow_pickle=True)
    X = data['features']
    y = data['labels']
    
    metadata = {
        'layer_names': data['layer_names'].tolist() if 'layer_names' in data else None,
        'attack_type': str(data['attack_type']) if 'attack_type' in data else 'unknown',
        'clean_acc': float(data['clean_acc']) if 'clean_acc' in data else None,
        'adv_acc': float(data['adv_acc']) if 'adv_acc' in data else None,
    }
    
    print(f"✓ Loaded features: {X.shape}")
    print(f"   Attack type: {metadata['attack_type']}")
    
    return X, y, metadata


def load_lr_detector(model_path: str):
    """加载 Logistic Regression 检测器"""
    print(f"\n📥 Loading LR detector from {model_path}...")
    detector = LogisticRegressionDetector()
    detector.load(model_path)
    return detector


def load_mlp_detector(model_path: str, input_dim: int, device: str = 'cuda'):
    """加载 MLP 检测器"""
    print(f"\n📥 Loading MLP detector from {model_path}...")
    detector = MLPDetectorTrainer(input_dim=input_dim, device=device)
    detector.load(model_path)
    return detector


def evaluate_and_visualize(detector, X, y, detector_name, metadata, args):
    """评估检测器并生成可视化"""
    
    print(f"\n{'='*70}")
    print(f"📊 Evaluating {detector_name} Detector")
    print(f"{'='*70}\n")
    
    # 预测
    y_pred = detector.predict(X)
    y_proba = detector.predict_proba(X)
    
    # 评估
    metrics = evaluate_detector(y, y_pred, y_proba)
    print_evaluation_results(metrics)
    
    # 可视化
    if args.visualize:
        figures_dir = os.path.join(args.output_dir, 'figures')
        os.makedirs(figures_dir, exist_ok=True)
        
        attack_type = metadata.get('attack_type', 'unknown')
        
        # 1. 混淆矩阵
        print("\n📈 Generating confusion matrix...")
        cm_path = os.path.join(figures_dir, f'{detector_name}_confusion_matrix_{attack_type}.png')
        plot_confusion_matrix(
            y, y_pred,
            classes=['Clean', 'Adversarial'],
            title=f'{detector_name} - Confusion Matrix ({attack_type.upper()})',
            save_path=cm_path
        )
        
        # 2. ROC 曲线
        print("📈 Generating ROC curve...")
        roc_path = os.path.join(figures_dir, f'{detector_name}_roc_curve_{attack_type}.png')
        plot_roc_curve(
            y, y_proba,
            title=f'{detector_name} - ROC Curve ({attack_type.upper()})',
            save_path=roc_path
        )
        
        # 3. t-SNE 可视化
        if args.tsne:
            print("📈 Generating t-SNE visualization...")
            tsne_path = os.path.join(figures_dir, f'{detector_name}_tsne_{attack_type}.png')
            plot_tsne(
                X, y,
                title=f't-SNE Visualization of Features ({attack_type.upper()})',
                save_path=tsne_path,
                label_names=['Clean Sample', 'Adversarial Sample']
            )
    
    return metrics


def main(args):
    """主评估流程"""
    
    print(f"\n{'='*70}")
    print(f"🔍 Evaluating Adversarial Sample Detector")
    print(f"{'='*70}")
    print(f"Feature file: {args.feature_path}")
    print(f"Detector type: {args.detector}")
    print(f"{'='*70}\n")
    
    # 加载特征
    X, y, metadata = load_features(args.feature_path)
    
    # 如果需要，划分测试集
    if args.use_split:
        print("\n📦 Splitting dataset for evaluation...")
        _, X_test, _, y_test = train_test_split(
            X, y, test_size=args.test_size, random_state=42, stratify=y
        )
        X, y = X_test, y_test
        print(f"✓ Using {len(X)} test samples")
    else:
        print(f"\n📦 Using all {len(X)} samples for evaluation")
    
    # 加载并评估检测器
    if args.detector == 'lr':
        detector = load_lr_detector(args.model_path)
        metrics = evaluate_and_visualize(detector, X, y, 'LogisticRegression', metadata, args)
    
    elif args.detector == 'mlp':
        device = 'cuda' if torch.cuda.is_available() and args.use_cuda else 'cpu'
        detector = load_mlp_detector(args.model_path, input_dim=X.shape[1], device=device)
        metrics = evaluate_and_visualize(detector, X, y, 'MLP', metadata, args)
    
    elif args.detector == 'both':
        # 评估两种检测器
        print("\n🔄 Evaluating both detectors...\n")
        
        # LR 检测器
        lr_model_path = os.path.join(os.path.dirname(args.model_path), 'lr_detector.pkl')
        if os.path.exists(lr_model_path):
            detector_lr = load_lr_detector(lr_model_path)
            metrics_lr = evaluate_and_visualize(detector_lr, X, y, 'LogisticRegression', metadata, args)
        else:
            print(f"⚠ LR detector not found at {lr_model_path}")
            metrics_lr = None
        
        # MLP 检测器
        mlp_model_path = os.path.join(os.path.dirname(args.model_path), 'mlp_detector.pth')
        if os.path.exists(mlp_model_path):
            device = 'cuda' if torch.cuda.is_available() and args.use_cuda else 'cpu'
            detector_mlp = load_mlp_detector(mlp_model_path, input_dim=X.shape[1], device=device)
            metrics_mlp = evaluate_and_visualize(detector_mlp, X, y, 'MLP', metadata, args)
        else:
            print(f"⚠ MLP detector not found at {mlp_model_path}")
            metrics_mlp = None
        
        # 比较
        if metrics_lr and metrics_mlp:
            print("\n" + "="*70)
            print("📊 Detector Comparison Summary")
            print("="*70)
            print(f"\n{'Metric':<20} {'Logistic Regression':<25} {'MLP':<25}")
            print("-" * 70)
            for key in ['accuracy', 'precision', 'recall', 'f1_score', 'auc']:
                if key in metrics_lr and key in metrics_mlp:
                    lr_val = metrics_lr[key] * 100
                    mlp_val = metrics_mlp[key] * 100
                    better = '✓' if mlp_val > lr_val else ''
                    print(f"{key.upper():<20} {lr_val:>20.2f}%   {mlp_val:>20.2f}%  {better}")
            print("="*70)
    
    else:
        raise ValueError(f"Unknown detector type: {args.detector}")
    
    # 生成报告
    if args.save_report:
        report_path = os.path.join(args.output_dir, 'evaluation_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("="*70 + "\n")
            f.write("Adversarial Sample Detector - Evaluation Report\n")
            f.write("="*70 + "\n\n")
            f.write(f"Attack Type: {metadata.get('attack_type', 'unknown').upper()}\n")
            f.write(f"Detector Type: {args.detector.upper()}\n")
            f.write(f"Test Samples: {len(X)}\n\n")
            
            if args.detector in ['lr', 'mlp']:
                f.write("Evaluation Metrics:\n")
                f.write("-"*70 + "\n")
                for key, value in metrics.items():
                    f.write(f"{key.upper()}: {value*100:.2f}%\n")
            
            f.write("\n" + "="*70 + "\n")
        
        print(f"\n✓ Evaluation report saved to {report_path}")
    
    print("\n" + "="*70)
    print("✅ Evaluation Completed Successfully!")
    print("="*70)
    if args.visualize:
        print(f"Visualizations saved to: {os.path.join(args.output_dir, 'figures')}/")
    print("="*70 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate Adversarial Sample Detector')
    
    # 数据和模型参数
    parser.add_argument('--feature-path', type=str, required=True,
                        help='Path to extracted features (.npz file)')
    parser.add_argument('--model-path', type=str, required=True,
                        help='Path to trained detector model')
    parser.add_argument('--detector', type=str, default='lr',
                        choices=['lr', 'mlp', 'both'],
                        help='Detector type to evaluate (default: lr)')
    
    # 数据划分
    parser.add_argument('--use-split', action='store_true',
                        help='Use train/test split (same as training)')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set ratio if using split (default: 0.2)')
    
    # 可视化参数
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualizations')
    parser.add_argument('--tsne', action='store_true',
                        help='Generate t-SNE visualization (slow for large datasets)')
    
    # 其他参数
    parser.add_argument('--use-cuda', action='store_true',
                        help='Use CUDA for MLP evaluation')
    parser.add_argument('--output-dir', type=str, default='./results',
                        help='Output directory (default: ./results)')
    parser.add_argument('--save-report', action='store_true',
                        help='Save evaluation report to text file')
    
    args = parser.parse_args()
    
    main(args)




