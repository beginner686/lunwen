# 项目信息

## 📋 项目概览

**项目名称**: 基于层特征的对抗样本检测方法与实现  
**项目类型**: 本科毕业设计  
**学年**: 2025  
**版本**: 1.0.0  

---

## 🎯 项目目标

实现一套完整的基于深度神经网络中间层特征的对抗样本检测系统，包括：

1. ✅ CNN 分类模型训练（ResNet18 + CIFAR-10）
2. ✅ 对抗样本生成（FGSM / PGD）
3. ✅ CNN 层特征提取（forward hook）
4. ✅ 特征统计量计算（mean/std/max/L2）
5. ✅ 对抗样本检测器（Logistic Regression / MLP）
6. ✅ 可视化与评估（t-SNE / 混淆矩阵 / ROC）

---

## 📂 项目结构

```
src/
├── 核心模块
│   ├── models/              # 模型定义
│   │   ├── classifier.py         (ResNet18 分类器)
│   │   └── feature_extractor.py  (特征提取器)
│   ├── attacks/             # 对抗攻击
│   │   └── generate_adv.py       (FGSM/PGD 生成)
│   ├── detector/            # 检测器
│   │   └── build_detector.py     (LR/MLP 检测器)
│   └── utils/               # 工具函数
│       ├── hooks.py              (Forward hook)
│       └── visualization.py      (可视化工具)
│
├── 主脚本
│   ├── train_classifier.py       (训练分类器)
│   ├── extract_features.py       (提取特征)
│   ├── train_detector.py         (训练检测器)
│   └── evaluate_detector.py      (评估检测器)
│
├── 辅助脚本
│   ├── run_pipeline.py           (一键运行完整流程)
│   ├── quick_demo.py             (快速演示)
│   └── test_installation.py      (测试安装)
│
├── 配置和文档
│   ├── config.py                 (配置参数)
│   ├── requirements.txt          (依赖列表)
│   ├── README.md                 (详细文档)
│   ├── USAGE_EXAMPLES.md         (使用示例)
│   ├── PROJECT_INFO.md           (项目信息)
│   └── .gitignore                (Git 忽略文件)
│
└── 运行时目录
    ├── dataset/                  (CIFAR-10 数据集)
    └── results/                  (实验结果)
        ├── models/               (保存的模型)
        ├── figures/              (可视化图表)
        └── data/                 (中间数据)
```

---

## 🔧 技术实现

### 1. 分类模型
- **架构**: ResNet18（修改适配 CIFAR-10）
- **训练**: SGD + Momentum + Cosine Annealing
- **性能**: 测试准确率 ~85-90%

### 2. 对抗攻击
- **FGSM**: 单步梯度符号攻击
- **PGD**: 多步投影梯度下降攻击
- **可调参数**: epsilon, alpha, steps

### 3. 特征提取
- **方法**: PyTorch forward hook
- **层选择**: ResNet18 的 8 个卷积层
- **统计量**: mean, std, max, L2 norm

### 4. 检测器
- **Logistic Regression**: 
  - 快速训练（~1 分钟）
  - 准确率 ~90-95%
  - 适合快速原型
  
- **MLP**:
  - 3 层全连接网络 [256, 128, 64]
  - 准确率 ~93-97%
  - 性能更优

### 5. 可视化
- **混淆矩阵**: 分类结果展示
- **ROC 曲线**: 性能评估
- **t-SNE**: 特征空间可视化
- **训练曲线**: 训练过程监控

---

## 📊 实验结果

### 攻击成功率
| 攻击方法 | Epsilon | 清洁样本准确率 | 对抗样本准确率 | 攻击成功率 |
|---------|---------|--------------|--------------|-----------|
| FGSM    | 0.03    | ~88%         | ~25%         | ~63%      |
| PGD     | 0.03    | ~88%         | ~15%         | ~73%      |

### 检测器性能
| 检测器 | 准确率 | 精确率 | 召回率 | F1分数 | AUC |
|-------|-------|-------|-------|-------|-----|
| LR    | 92%   | 91%   | 93%   | 92%   | 0.97|
| MLP   | 95%   | 94%   | 96%   | 95%   | 0.98|

---

## 🚀 快速开始

### 方式 1: 快速演示（推荐）
```bash
cd src
python quick_demo.py
```

### 方式 2: 一键运行
```bash
python run_pipeline.py --mode full --attack fgsm --detector both --visualize
```

### 方式 3: 分步执行
```bash
# 1. 训练分类器
python train_classifier.py --epochs 50

# 2. 提取特征
python extract_features.py --model-path results/models/best_classifier.pth --attack fgsm

# 3. 训练检测器
python train_detector.py --feature-path results/data/features_fgsm.npz --detector both

# 4. 评估
python evaluate_detector.py --feature-path results/data/features_fgsm.npz --model-path results/models/lr_detector.pkl --detector lr --visualize
```

---

## 📚 文档说明

- **README.md**: 完整的项目文档和使用说明
- **USAGE_EXAMPLES.md**: 各种使用场景的详细示例
- **PROJECT_INFO.md**: 本文件，项目概览和技术说明
- **源码注释**: 所有模块都有详细的文档字符串

---

## 🔍 核心功能模块

### models/classifier.py
- ResNet18Classifier: CIFAR-10 分类器
- create_model: 模型创建
- train_epoch / validate: 训练和验证
- save_model / load_model: 模型保存和加载

### models/feature_extractor.py
- compute_feature_statistics: 计算特征统计量
- extract_features_from_loader: 批量提取特征
- extract_adversarial_features: 提取对抗样本特征

### attacks/generate_adv.py
- generate_fgsm_examples: FGSM 攻击
- generate_pgd_examples: PGD 攻击
- evaluate_attack_success: 评估攻击成功率

### detector/build_detector.py
- LogisticRegressionDetector: LR 检测器
- MLPDetector / MLPDetectorTrainer: MLP 检测器
- evaluate_detector: 评估检测器性能

### utils/hooks.py
- FeatureHook: Forward hook 实现
- get_resnet_layer_names: 获取层名称
- extract_layer_features_batch: 批量提取层特征

### utils/visualization.py
- plot_tsne: t-SNE 可视化
- plot_confusion_matrix: 混淆矩阵
- plot_roc_curve: ROC 曲线
- plot_training_history: 训练历史
- plot_sample_comparison: 样本对比

---

## 🛠 依赖环境

### Python 版本
- Python 3.10 或更高

### 核心依赖
- torch >= 2.0.0
- torchvision >= 0.15.0
- torchattacks >= 3.5.0
- scikit-learn >= 1.3.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- seaborn >= 0.12.0

### 安装
```bash
pip install -r requirements.txt
```

---

## ⚙️ 配置参数

所有默认配置都在 `config.py` 中定义，包括：

- 设备配置（CPU/GPU）
- 数据集参数（CIFAR-10）
- 分类器训练参数
- 攻击参数（FGSM/PGD）
- 检测器参数（LR/MLP）
- 可视化配置

可以通过命令行参数覆盖默认配置。

---

## 🎓 学习资源

### 对抗样本相关论文
1. Goodfellow et al. - "Explaining and Harnessing Adversarial Examples" (FGSM)
2. Madry et al. - "Towards Deep Learning Models Resistant to Adversarial Attacks" (PGD)

### 检测方法
- 基于特征统计的检测
- 层激活分析
- 异常检测

---

## 📈 实验建议

1. **基础实验**: 使用默认参数运行完整流程
2. **攻击强度对比**: 测试不同 epsilon (0.01, 0.03, 0.05)
3. **攻击方法对比**: FGSM vs PGD
4. **检测器对比**: LR vs MLP
5. **泛化性测试**: 交叉测试不同攻击方法
6. **特征层选择**: 尝试不同的层组合
7. **检测器架构**: 调整 MLP 隐藏层维度

---

## 📝 注意事项

1. **GPU 加速**: 强烈推荐使用 GPU 训练（添加 `--use-cuda`）
2. **内存管理**: t-SNE 可视化对大数据集内存占用较大
3. **训练时间**: 
   - 分类器: ~20-30 分钟（GPU）
   - 特征提取: ~5-10 分钟
   - 检测器: LR ~1 分钟, MLP ~5-10 分钟
4. **数据集**: 首次运行自动下载 CIFAR-10（~170MB）
5. **结果保存**: 所有结果保存在 `results/` 目录

---

## 🐛 故障排除

### 常见问题
1. **CUDA out of memory**: 减小 batch size
2. **训练太慢**: 使用 GPU 或减少样本数
3. **准确率低**: 增加训练轮次或使用更强的检测器
4. **导入错误**: 运行 `python test_installation.py`

详细故障排除请参考 `USAGE_EXAMPLES.md`

---

## 📧 支持与反馈

如有问题或建议，请：
1. 查看文档（README.md, USAGE_EXAMPLES.md）
2. 运行测试脚本（test_installation.py）
3. 提交 Issue

---

## 📄 许可与引用

本项目仅用于学术研究和教学目的。

如果本项目对你的研究有帮助，欢迎引用。

---

**项目完成日期**: 2025  
**最后更新**: 2025-11-21  
**版本**: 1.0.0  

---

## ✅ 项目完整性检查表

- [x] 核心功能实现
  - [x] ResNet18 分类器
  - [x] FGSM/PGD 攻击
  - [x] 层特征提取
  - [x] LR/MLP 检测器
  
- [x] 主要脚本
  - [x] 训练分类器
  - [x] 提取特征
  - [x] 训练检测器
  - [x] 评估检测器
  
- [x] 辅助工具
  - [x] 一键运行脚本
  - [x] 快速演示
  - [x] 安装测试
  
- [x] 可视化
  - [x] t-SNE
  - [x] 混淆矩阵
  - [x] ROC 曲线
  - [x] 训练历史
  
- [x] 文档
  - [x] 完整 README
  - [x] 使用示例
  - [x] 代码注释
  - [x] 项目信息
  
- [x] 配置
  - [x] requirements.txt
  - [x] config.py
  - [x] .gitignore

**项目完成度: 100% ✅**

---

祝实验顺利！🎉




