# 基于层特征的对抗样本检测系统

本科毕业设计项目（Software Engineering, 2025）

---

## 📌 项目简介

本项目实现了一套基于 **深度神经网络中间层特征（Layer Features）** 的 **对抗样本检测系统**。

对抗样本是指对原始图像加入极小扰动，使得肉眼几乎不可见，但会严重误导深度模型。本项目基于以下思想：

> **正常样本与对抗样本在 CNN 中间层的激活特征分布不同。  
> 通过提取多层特征并进行统计分析，可以构建有效的对抗样本检测模型。**

本项目包括以下完整流程：

- CNN 分类模型训练（ResNet18）
- 多种对抗样本生成（FGSM / PGD）
- CNN 层特征提取（使用 forward hook）
- 特征统计量提取（mean/std/max/L2）
- 对抗样本检测器训练（Logistic Regression / MLP）
- 可视化与效果评估（t-SNE & 混淆矩阵）

本项目具备可复现性，可直接运行。

---

## 🛠 技术栈

| 模块 | 技术 |
|------|------|
| 深度学习 | PyTorch |
| 对抗样本生成 | torchattacks |
| 数据集 | CIFAR-10 |
| 检测器 | sklearn / PyTorch |
| 可视化 | matplotlib + TSNE |
| 环境管理 | Python 3.10+ |

---

## 📁 项目目录结构

```
src/
├── dataset/                    # 数据集自动下载目录
├── results/                    # 结果保存目录
│   ├── models/                # 保存的模型
│   ├── figures/               # 可视化图表
│   └── data/                  # 中间数据
├── models/
│   ├── __init__.py
│   ├── classifier.py          # ResNet18 模型 & 训练代码
│   └── feature_extractor.py   # 层特征提取模块
├── attacks/
│   ├── __init__.py
│   └── generate_adv.py        # FGSM/PGD 生成对抗样本
├── detector/
│   ├── __init__.py
│   └── build_detector.py      # 构建对抗样本检测器
├── utils/
│   ├── __init__.py
│   ├── hooks.py               # forward hook 工具
│   └── visualization.py       # t-SNE & 可视化
├── train_classifier.py        # 训练分类模型
├── extract_features.py        # 提取层特征
├── train_detector.py          # 训练检测器
├── evaluate_detector.py       # 测试与可视化
├── requirements.txt           # 依赖库
└── README.md                  # 项目说明
```

---

## ⚙️ 环境配置

### 1. 创建虚拟环境（推荐）

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
```

### 2. 安装依赖

```bash
cd src
pip install -r requirements.txt
```

如果有 GPU，请确保安装了 CUDA 版本的 PyTorch。

---

## 🚀 快速开始

### 步骤 1: 训练 CIFAR-10 分类器

```bash
cd src
python train_classifier.py --epochs 50 --batch-size 128 --lr 0.1
```

**参数说明：**
- `--epochs`: 训练轮数（默认 50）
- `--batch-size`: 批次大小（默认 128）
- `--lr`: 学习率（默认 0.1）
- `--output-dir`: 输出目录（默认 ./results）

训练完成后，模型将保存在 `results/models/best_classifier.pth`

### 步骤 2: 提取层特征

```bash
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack fgsm \
  --epsilon 0.03 \
  --save-adv
```

**参数说明：**
- `--model-path`: 训练好的分类器路径
- `--attack`: 攻击类型（fgsm 或 pgd）
- `--epsilon`: 扰动幅度（默认 0.03）
- `--save-adv`: 保存对抗样本
- `--num-samples`: 限制样本数量（用于快速测试）

生成 PGD 对抗样本：

```bash
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack pgd \
  --epsilon 0.03 \
  --alpha 0.007 \
  --steps 10
```

特征将保存在 `results/data/features_fgsm.npz` 或 `features_pgd.npz`

### 步骤 3: 训练检测器

**训练 Logistic Regression 检测器：**

```bash
python train_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --detector lr \
  --test-size 0.2
```

**训练 MLP 检测器：**

```bash
python train_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --detector mlp \
  --epochs 50 \
  --batch-size 128 \
  --lr 0.001 \
  --use-cuda \
  --plot
```

**同时训练两种检测器：**

```bash
python train_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --detector both \
  --use-cuda \
  --plot
```

**参数说明：**
- `--feature-path`: 提取的特征文件路径
- `--detector`: 检测器类型（lr/mlp/both）
- `--test-size`: 测试集比例（默认 0.2）
- `--use-cuda`: 使用 GPU（MLP）
- `--plot`: 绘制训练历史

模型将保存在 `results/models/`

### 步骤 4: 评估检测器

```bash
python evaluate_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --model-path results/models/lr_detector.pkl \
  --detector lr \
  --visualize \
  --tsne \
  --save-report \
  --use-split
```

**参数说明：**
- `--model-path`: 训练好的检测器路径
- `--detector`: 检测器类型（lr/mlp/both）
- `--visualize`: 生成可视化（混淆矩阵、ROC 曲线）
- `--tsne`: 生成 t-SNE 可视化（耗时较长）
- `--save-report`: 保存评估报告
- `--use-split`: 使用与训练相同的划分

评估 MLP 检测器：

```bash
python evaluate_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --model-path results/models/mlp_detector.pth \
  --detector mlp \
  --visualize \
  --use-cuda
```

评估结果和可视化将保存在 `results/figures/`

---

## 📊 预期结果

### 分类器性能
- CIFAR-10 测试准确率：~85-90%
- 对抗样本准确率：~10-30%（攻击成功）

### 检测器性能
- **Logistic Regression**: 准确率 ~90-95%
- **MLP**: 准确率 ~93-97%
- **AUC**: ~0.95-0.99

### 可视化示例
1. **混淆矩阵**：展示检测器的分类结果
2. **ROC 曲线**：展示检测器的性能曲线
3. **t-SNE 可视化**：展示正常样本和对抗样本在特征空间的分布

---

## 🔬 实验建议

### 1. 不同攻击强度

```bash
# 弱攻击 (eps=0.01)
python extract_features.py --model-path results/models/best_classifier.pth --attack fgsm --epsilon 0.01

# 中等攻击 (eps=0.03)
python extract_features.py --model-path results/models/best_classifier.pth --attack fgsm --epsilon 0.03

# 强攻击 (eps=0.05)
python extract_features.py --model-path results/models/best_classifier.pth --attack fgsm --epsilon 0.05
```

### 2. 对比不同攻击方法

```bash
# FGSM 攻击
python extract_features.py --model-path results/models/best_classifier.pth --attack fgsm
python train_detector.py --feature-path results/data/features_fgsm.npz --detector both

# PGD 攻击
python extract_features.py --model-path results/models/best_classifier.pth --attack pgd
python train_detector.py --feature-path results/data/features_pgd.npz --detector both
```

### 3. 快速测试（使用少量样本）

```bash
# 使用 1000 个样本快速测试
python extract_features.py \
  --model-path results/models/best_classifier.pth \
  --attack fgsm \
  --num-samples 1000

python train_detector.py \
  --feature-path results/data/features_fgsm.npz \
  --detector mlp \
  --epochs 20
```

---

## 📝 注意事项

1. **GPU 加速**：使用 `--use-cuda` 参数可以显著加速 MLP 训练
2. **内存占用**：t-SNE 可视化对大数据集内存占用较大，建议使用采样
3. **训练时间**：
   - 分类器训练：~20-30 分钟（GPU）
   - 特征提取：~5-10 分钟
   - 检测器训练：LR ~1 分钟，MLP ~5-10 分钟
4. **数据集**：首次运行会自动下载 CIFAR-10 数据集（~170MB）

---

## 🐛 常见问题

### Q1: CUDA out of memory
**解决方案**：减小 batch size
```bash
python train_classifier.py --batch-size 64
```

### Q2: 特征提取太慢
**解决方案**：使用 `--num-samples` 限制样本数量
```bash
python extract_features.py --model-path ... --num-samples 2000
```

### Q3: 检测器准确率过高（可能过拟合）
**解决方案**：使用不同攻击方法测试泛化性能

---

## 📚 参考文献

1. **对抗样本生成**:
   - Goodfellow et al., "Explaining and Harnessing Adversarial Examples" (FGSM)
   - Madry et al., "Towards Deep Learning Models Resistant to Adversarial Attacks" (PGD)

2. **对抗样本检测**:
   - 基于特征统计的检测方法
   - 层激活分析方法

---

## 📧 联系方式

如有问题，请提交 Issue 或联系项目负责人。

---

## 📄 许可证

本项目仅用于学术研究和教学目的。

---

**祝实验顺利！🎉**




