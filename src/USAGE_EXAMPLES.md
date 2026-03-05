# 使用示例

本文档提供各种使用场景的详细示例。

---

## 📚 目录

1. [快速开始](#快速开始)
2. [基础使用](#基础使用)
3. [高级用法](#高级用法)
4. [自定义实验](#自定义实验)
5. [故障排除](#故障排除)

---

## 快速开始

### 示例 1: 一键快速演示

最简单的方式，适合首次使用：

```bash
cd src
python quick_demo.py
```

这将使用少量样本快速验证整个系统功能。

### 示例 2: 使用流水线脚本

完整运行整个流程：

```bash
python run_pipeline.py --mode full --attack fgsm --detector both --visualize --use-cuda
```

---

## 基础使用

### 示例 3: 训练分类器

```bash
# 基础训练（50 轮）
python train_classifier.py --epochs 50 --batch-size 128 --lr 0.1

# 快速训练（10 轮）用于测试
python train_classifier.py --epochs 10 --batch-size 64

# 长时间训练以获得更高精度
python train_classifier.py --epochs 100 --batch-size 128 --lr 0.1
```

### 示例 4: 生成 FGSM 对抗样本

```bash
# 使用默认参数
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack fgsm

# 弱攻击（小扰动）
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack fgsm \
  --epsilon 0.01

# 强攻击（大扰动）
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack fgsm \
  --epsilon 0.05
```

### 示例 5: 生成 PGD 对抗样本

```bash
# 标准 PGD 攻击
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack pgd \
  --epsilon 0.03 \
  --alpha 0.007 \
  --steps 10

# 更强的 PGD 攻击（更多迭代）
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack pgd \
  --epsilon 0.03 \
  --alpha 0.005 \
  --steps 20
```

### 示例 6: 训练检测器

```bash
# 只训练 Logistic Regression
python train_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --detector lr

# 只训练 MLP（使用 GPU）
python train_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --detector mlp \
  --epochs 50 \
  --use-cuda \
  --plot

# 同时训练两种检测器并对比
python train_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --detector both \
  --use-cuda \
  --plot
```

### 示例 7: 评估检测器

```bash
# 评估 LR 检测器（带可视化）
python evaluate_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --model-path results/models/lr_detector.pkl \
  --detector lr \
  --visualize \
  --save-report \
  --use-split

# 评估 MLP 检测器（包含 t-SNE）
python evaluate_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --model-path results/models/mlp_detector.pth \
  --detector mlp \
  --visualize \
  --tsne \
  --use-cuda \
  --use-split

# 同时评估两种检测器
python evaluate_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --model-path results/models/ \
  --detector both \
  --visualize \
  --use-split
```

---

## 高级用法

### 示例 8: 对比不同攻击强度

测试检测器对不同攻击强度的鲁棒性：

```bash
# 生成不同强度的对抗样本
for eps in 0.01 0.02 0.03 0.04 0.05; do
  python extract_features.py \
    --model-path results/models/best_classifier.pth \
    --attack fgsm \
    --epsilon $eps
  
  mv results/data/features_fgsm.npz results/data/features_fgsm_eps${eps}.npz
done

# 分别训练检测器
for eps in 0.01 0.02 0.03 0.04 0.05; do
  python train_detector.py \
    --feature-path results/data/features_fgsm_eps${eps}.npz \
    --detector lr
  
  mv results/models/lr_detector.pkl results/models/lr_detector_eps${eps}.pkl
done
```

### 示例 9: 交叉测试（泛化性能）

用 FGSM 训练的检测器检测 PGD 样本：

```bash
# 1. 用 FGSM 训练检测器
python extract_features.py --model-path results/models/best_classifier.pth --attack fgsm
python train_detector.py --feature-path results/data/features_fgsm.npz --detector mlp --use-cuda

# 2. 生成 PGD 样本
python extract_features.py --model-path results/models/best_classifier.pth --attack pgd

# 3. 用 FGSM 训练的检测器评估 PGD 样本
python evaluate_detector.py \
  --feature-path results/data/features_pgd.npz \
  --model-path results/models/mlp_detector.pth \
  --detector mlp \
  --visualize \
  --use-cuda
```

### 示例 10: 批量实验

运行多组实验并保存到不同目录：

```bash
# 实验 1: FGSM 检测
python run_pipeline.py \
  --mode full \
  --attack fgsm \
  --detector both \
  --visualize \
  --use-cuda

# 将结果移到专门的目录
mkdir -p experiments/fgsm_exp
mv results/* experiments/fgsm_exp/

# 实验 2: PGD 检测
python run_pipeline.py \
  --mode full \
  --attack pgd \
  --detector both \
  --visualize \
  --use-cuda

mkdir -p experiments/pgd_exp
mv results/* experiments/pgd_exp/
```

### 示例 11: 只使用部分数据集（快速测试）

```bash
# 使用 1000 个样本进行快速测试
python run_pipeline.py \
  --mode full \
  --attack fgsm \
  --detector mlp \
  --num-samples 1000 \
  --epochs 20 \
  --detector-epochs 20 \
  --visualize
```

---

## 自定义实验

### 示例 12: 修改 MLP 架构

编辑 `detector/build_detector.py` 中的 `MLPDetector` 类：

```python
# 修改隐藏层维度
def __init__(self, input_dim: int, hidden_dims: list = [512, 256, 128]):
    ...
```

然后重新训练：

```bash
python train_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --detector mlp \
  --epochs 50
```

### 示例 13: 使用不同的特征层

编辑 `utils/hooks.py` 中的 `get_resnet_layer_names()` 函数：

```python
def get_resnet_layer_names() -> List[str]:
    # 只使用后面的层
    layer_names = [
        'layer3.0.conv1',
        'layer3.1.conv2',
        'layer4.0.conv1',
        'layer4.1.conv2',
    ]
    return layer_names
```

### 示例 14: 自定义攻击参数

使用更强的 PGD 攻击：

```bash
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack pgd \
  --epsilon 0.05 \
  --alpha 0.01 \
  --steps 40
```

---

## 故障排除

### 问题 1: CUDA Out of Memory

```bash
# 解决方案：减小 batch size
python train_classifier.py --batch-size 64
python train_detector.py --feature-path ... --batch-size 64
```

### 问题 2: 训练太慢

```bash
# 使用更少的 epochs 和样本
python run_pipeline.py \
  --mode full \
  --epochs 10 \
  --detector-epochs 20 \
  --num-samples 2000
```

### 问题 3: 检测准确率太低

可能原因和解决方案：

1. **分类器性能不足**：训练更多轮次
   ```bash
   python train_classifier.py --epochs 100
   ```

2. **攻击太弱**：增加扰动
   ```bash
   python extract_features.py ... --epsilon 0.05
   ```

3. **检测器欠拟合**：增加训练轮次或使用 MLP
   ```bash
   python train_detector.py ... --detector mlp --epochs 100
   ```

### 问题 4: 可视化显示异常

```bash
# 确保使用正确的参数
python evaluate_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --model-path results/models/lr_detector.pkl \
  --detector lr \
  --visualize \
  --use-split  # 重要！使用相同的数据划分
```

---

## 完整工作流示例

### 完整实验流程

```bash
# 步骤 1: 测试安装
python test_installation.py

# 步骤 2: 训练分类器
python train_classifier.py --epochs 50 --batch-size 128

# 步骤 3: 生成 FGSM 对抗样本并提取特征
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack fgsm \
  --epsilon 0.03 \
  --save-adv

# 步骤 4: 训练两种检测器
python train_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --detector both \
  --use-cuda \
  --plot

# 步骤 5: 评估检测器（带完整可视化）
python evaluate_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --model-path results/models/ \
  --detector both \
  --visualize \
  --tsne \
  --save-report \
  --use-split

# 步骤 6: 生成 PGD 对抗样本并测试泛化性
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack pgd \
  --epsilon 0.03

python evaluate_detector.py \
  --feature-path results/data/features_pgd.npz \
  --model-path results/models/mlp_detector.pth \
  --detector mlp \
  --visualize \
  --use-cuda

# 完成！查看结果
echo "Results saved in:"
ls -la results/models/
ls -la results/figures/
cat results/evaluation_report.txt
```

---

## 注意事项

1. **首次运行**：会自动下载 CIFAR-10 数据集（~170MB）
2. **GPU 使用**：添加 `--use-cuda` 参数可以大幅加速训练
3. **结果保存**：所有结果默认保存在 `results/` 目录
4. **可视化**：使用 `--visualize` 生成图表，使用 `--tsne` 生成 t-SNE（较慢）
5. **快速测试**：使用 `--num-samples` 限制样本数量

---

## 更多帮助

- 查看命令帮助：`python <script>.py --help`
- 阅读源码注释：各模块都有详细的文档字符串
- 参考主文档：`README.md`

---

祝实验顺利！🎉




