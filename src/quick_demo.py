"""
快速演示脚本 - 使用少量样本快速测试整个流程
适合首次运行和功能验证
"""
import os
import sys
import subprocess


def run_cmd(cmd):
    """运行命令"""
    print(f"\n{'='*70}")
    print(f"Running: {cmd}")
    print('='*70)
    result = subprocess.run(cmd, shell=True)
    if result.returncode != 0:
        print("\n❌ Command failed!")
        sys.exit(1)
    print("✅ Success!\n")


def main():
    print("\n" + "="*70)
    print("🚀 Quick Demo - Adversarial Detection System")
    print("="*70)
    print("This demo will:")
    print("  1. Train a classifier for 10 epochs")
    print("  2. Generate FGSM adversarial examples (1000 samples)")
    print("  3. Train both LR and MLP detectors")
    print("  4. Evaluate and visualize results")
    print("\nEstimated time: 15-20 minutes (with GPU)")
    print("="*70)
    
    input("\nPress Enter to start...")
    
    # Step 1: Train classifier (quick)
    print("\n📌 Step 1/4: Training Classifier (10 epochs)...")
    run_cmd(f"{sys.executable} train_classifier.py --epochs 10 --batch-size 128")
    
    # Step 2: Extract features (limited samples)
    print("\n📌 Step 2/4: Extracting Features (1000 samples)...")
    run_cmd(f"{sys.executable} extract_features.py --model-path results/models/best_classifier.pth --attack fgsm --num-samples 1000 --save-adv")
    
    # Step 3: Train detectors
    print("\n📌 Step 3/4: Training Detectors...")
    run_cmd(f"{sys.executable} train_detector.py --feature-path results/data/features_fgsm.npz --detector both --epochs 30 --use-cuda --plot")
    
    # Step 4: Evaluate
    print("\n📌 Step 4/4: Evaluating and Visualizing...")
    run_cmd(f"{sys.executable} evaluate_detector.py --feature-path results/data/features_fgsm.npz --model-path results/models/lr_detector.pkl --detector both --visualize --save-report --use-split")
    
    print("\n" + "="*70)
    print("🎉 Quick Demo Completed!")
    print("="*70)
    print("\n📂 Check results in:")
    print("   - results/models/     (trained models)")
    print("   - results/figures/    (visualizations)")
    print("   - results/data/       (features and adversarial examples)")
    print("   - results/evaluation_report.txt  (detailed report)")
    print("="*70 + "\n")


if __name__ == '__main__':
    main()




