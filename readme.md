# 基于层特征的对抗样本检测方法与实现  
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
├── run_pipeline.py            # 一键运行完整流程
├── quick_demo.py              # 快速演示脚本
├── requirements.txt           # 依赖库
└── README.md                  # 详细项目说明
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

---

## 🚀 快速开始

### 方法一：一键快速演示（推荐新手）

```bash
cd src
python quick_demo.py
```

这将运行一个快速演示，使用少量样本验证整个系统功能（约 15-20 分钟）。

### 方法二：使用流水线脚本

**完整流程（推荐）：**

```bash
cd src
python run_pipeline.py --mode full --attack fgsm --detector both --visualize --use-cuda
```

**快速测试（使用 1000 个样本）：**

```bash
python run_pipeline.py --mode full --attack fgsm --detector both --num-samples 1000 --visualize
```

**只训练分类器：**

```bash
python run_pipeline.py --mode train --epochs 50
```

**使用已有分类器进行特征提取和检测：**

```bash
python run_pipeline.py --mode full --skip-classifier --model-path results/models/best_classifier.pth --attack pgd --detector mlp --visualize --use-cuda
```

### 方法三：分步执行

详细的分步执行指南请参考 `src/README.md`

---

## 📊 主要功能

### 1. 分类器训练
- 基于 ResNet18 的 CIFAR-10 分类器
- 支持数据增强和学习率调度
- 自动保存最佳模型

### 2. 对抗样本生成
- **FGSM** (Fast Gradient Sign Method): 快速单步攻击
- **PGD** (Projected Gradient Descent): 多步迭代攻击
- 可调节攻击强度（epsilon）

### 3. 层特征提取
- 使用 PyTorch forward hook 提取中间层激活
- 计算多种统计量：均值、标准差、最大值、L2 范数
- 支持批量处理和进度显示

### 4. 检测器训练
- **Logistic Regression**: 轻量级、训练快速
- **MLP**: 深度神经网络、性能更优
- 支持交叉验证和性能对比

### 5. 可视化分析
- **混淆矩阵**: 直观展示分类结果
- **ROC 曲线**: 评估检测器性能
- **t-SNE**: 可视化特征空间分布
- 训练历史曲线

---

## 📈 预期结果

| 指标 | Logistic Regression | MLP |
|------|---------------------|-----|
| 准确率 (Accuracy) | ~90-95% | ~93-97% |
| 精确率 (Precision) | ~88-93% | ~92-96% |
| 召回率 (Recall) | ~90-95% | ~93-97% |
| F1 分数 | ~89-94% | ~92-96% |
| AUC | ~0.95-0.98 | ~0.96-0.99 |

---

## 📝 命令行参数说明

### run_pipeline.py 主要参数

```bash
--mode            # 运行模式: full/train/extract/train_detector/evaluate
--attack          # 攻击类型: fgsm/pgd
--detector        # 检测器类型: lr/mlp/both
--epsilon         # 攻击扰动幅度 (默认: 0.03)
--num-samples     # 限制样本数量（快速测试用）
--use-cuda        # 使用 GPU 加速
--visualize       # 生成可视化
--tsne            # 生成 t-SNE 可视化
--skip-classifier # 跳过分类器训练，使用已有模型
```

完整参数列表请运行：
```bash
python run_pipeline.py --help
```

---

## 🔬 实验建议

1. **基础实验**: 使用默认参数运行完整流程
2. **攻击强度对比**: 测试不同 epsilon 值（0.01, 0.03, 0.05）
3. **攻击方法对比**: 对比 FGSM 和 PGD 的检测效果
4. **检测器对比**: 评估 LR 和 MLP 的性能差异
5. **泛化性测试**: 用 FGSM 训练的检测器检测 PGD 样本

---

## 📚 详细文档

更详细的使用说明、API 文档和实验指南请参考：
- `src/README.md` - 完整项目文档
- 各模块的源代码注释

---

## 🐛 常见问题

**Q: CUDA out of memory**  
A: 减小 batch size 或使用 CPU

**Q: 特征提取太慢**  
A: 使用 `--num-samples` 限制样本数量

**Q: 想要快速验证功能**  
A: 运行 `python quick_demo.py`

更多问题请查看 `src/README.md`

---

## 📧 支持

如有问题或建议，欢迎提交 Issue。




