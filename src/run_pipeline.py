"""
一键运行完整对抗样本检测流程
"""
import os
import sys
import argparse
import subprocess


def run_command(cmd, description):
    """运行命令并显示进度"""
    print("\n" + "="*80)
    print(f"📌 {description}")
    print("="*80)
    print(f"Running: {cmd}\n")
    
    result = subprocess.run(cmd, shell=True)
    
    if result.returncode != 0:
        print(f"\n❌ Error: {description} failed!")
        sys.exit(1)
    
    print(f"\n✅ {description} completed successfully!")


def main(args):
    """主流程"""
    
    print("\n" + "="*80)
    print("🚀 Running Complete Adversarial Detection Pipeline")
    print("="*80)
    print(f"Mode: {args.mode}")
    print(f"Attack: {args.attack}")
    print(f"Detector: {args.detector}")
    print("="*80)
    
    # 1. 训练分类器（如果需要）
    if args.mode in ['full', 'train']:
        if not args.skip_classifier:
            cmd = f"python train_classifier.py --epochs {args.epochs} --batch-size {args.batch_size} --lr {args.lr}"
            run_command(cmd, "Step 1: Training Classifier")
        else:
            print("\n⏭ Skipping classifier training (using existing model)")
    
    # 确定模型路径
    model_path = args.model_path or "results/models/best_classifier.pth"
    
    # 2. 提取特征
    if args.mode in ['full', 'extract']:
        cmd = f"python extract_features.py --model-path {model_path} --attack {args.attack} --epsilon {args.epsilon}"
        if args.attack == 'pgd':
            cmd += f" --alpha {args.alpha} --steps {args.pgd_steps}"
        if args.save_adv:
            cmd += " --save-adv"
        if args.num_samples:
            cmd += f" --num-samples {args.num_samples}"
        
        run_command(cmd, "Step 2: Extracting Features")
    
    # 确定特征路径
    feature_path = f"results/data/features_{args.attack}.npz"
    
    # 3. 训练检测器
    if args.mode in ['full', 'train_detector']:
        cmd = f"python train_detector.py --feature-path {feature_path} --detector {args.detector}"
        
        if args.detector in ['mlp', 'both']:
            cmd += f" --epochs {args.detector_epochs} --lr {args.detector_lr}"
            if args.use_cuda:
                cmd += " --use-cuda"
            if args.plot:
                cmd += " --plot"
        
        run_command(cmd, "Step 3: Training Detector")
    
    # 4. 评估检测器
    if args.mode in ['full', 'evaluate']:
        if args.detector == 'both':
            # 评估 LR
            cmd_lr = f"python evaluate_detector.py --feature-path {feature_path} --model-path results/models/lr_detector.pkl --detector lr --use-split"
            if args.visualize:
                cmd_lr += " --visualize"
            if args.tsne:
                cmd_lr += " --tsne"
            run_command(cmd_lr, "Step 4a: Evaluating LR Detector")
            
            # 评估 MLP
            cmd_mlp = f"python evaluate_detector.py --feature-path {feature_path} --model-path results/models/mlp_detector.pth --detector mlp --use-split"
            if args.visualize:
                cmd_mlp += " --visualize"
            if args.tsne:
                cmd_mlp += " --tsne"
            if args.use_cuda:
                cmd_mlp += " --use-cuda"
            run_command(cmd_mlp, "Step 4b: Evaluating MLP Detector")
        else:
            detector_ext = 'pkl' if args.detector == 'lr' else 'pth'
            cmd = f"python evaluate_detector.py --feature-path {feature_path} --model-path results/models/{args.detector}_detector.{detector_ext} --detector {args.detector} --use-split"
            if args.visualize:
                cmd += " --visualize"
            if args.tsne:
                cmd += " --tsne"
            if args.use_cuda and args.detector == 'mlp':
                cmd += " --use-cuda"
            if args.save_report:
                cmd += " --save-report"
            
            run_command(cmd, "Step 4: Evaluating Detector")
    
    print("\n" + "="*80)
    print("🎉 Pipeline Completed Successfully!")
    print("="*80)
    print("\n📂 Results saved in:")
    print(f"   - Models: results/models/")
    print(f"   - Figures: results/figures/")
    print(f"   - Data: results/data/")
    print("="*80 + "\n")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run Complete Adversarial Detection Pipeline')
    
    # 运行模式
    parser.add_argument('--mode', type=str, default='full',
                        choices=['full', 'train', 'extract', 'train_detector', 'evaluate'],
                        help='Pipeline mode (default: full)')
    
    # 分类器训练参数
    parser.add_argument('--skip-classifier', action='store_true',
                        help='Skip classifier training (use existing model)')
    parser.add_argument('--model-path', type=str, default=None,
                        help='Path to existing classifier model')
    parser.add_argument('--epochs', type=int, default=30,
                        help='Classifier training epochs (default: 30)')
    parser.add_argument('--batch-size', type=int, default=128,
                        help='Batch size (default: 128)')
    parser.add_argument('--lr', type=float, default=0.1,
                        help='Learning rate (default: 0.1)')
    
    # 攻击参数
    parser.add_argument('--attack', type=str, default='fgsm',
                        choices=['fgsm', 'pgd'],
                        help='Attack type (default: fgsm)')
    parser.add_argument('--epsilon', type=float, default=0.03,
                        help='Attack epsilon (default: 0.03)')
    parser.add_argument('--alpha', type=float, default=0.007,
                        help='PGD alpha (default: 0.007)')
    parser.add_argument('--pgd-steps', type=int, default=10,
                        help='PGD steps (default: 10)')
    parser.add_argument('--save-adv', action='store_true',
                        help='Save adversarial examples')
    parser.add_argument('--num-samples', type=int, default=None,
                        help='Limit number of samples (for quick test)')
    
    # 检测器参数
    parser.add_argument('--detector', type=str, default='both',
                        choices=['lr', 'mlp', 'both'],
                        help='Detector type (default: both)')
    parser.add_argument('--detector-epochs', type=int, default=50,
                        help='MLP detector epochs (default: 50)')
    parser.add_argument('--detector-lr', type=float, default=0.001,
                        help='MLP detector learning rate (default: 0.001)')
    
    # 通用参数
    parser.add_argument('--use-cuda', action='store_true',
                        help='Use CUDA acceleration')
    parser.add_argument('--visualize', action='store_true',
                        help='Generate visualizations')
    parser.add_argument('--tsne', action='store_true',
                        help='Generate t-SNE visualization')
    parser.add_argument('--plot', action='store_true',
                        help='Plot training history')
    parser.add_argument('--save-report', action='store_true',
                        help='Save evaluation report')
    
    args = parser.parse_args()
    
    main(args)




