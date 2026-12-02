# Ovary Ultrasound Image Segmentation

> 基于 2D U-Net 的三维卵巢超声结构分割与影像质控研究

## 项目简介

本项目面向生殖超声影像研究，目标是从三维超声体积中勾画单侧卵巢的边界，为后续的卵巢体积定量研究和人工复核提供结构掩码。2D U-Net 逐层分割超声影像，随后将二值掩码重建到原始三维体素网格，保留体积的尺寸、间距和原点。

- **数据集**　USOVA3D 三维卵巢超声，训练包包含 16 个体积及两位专家的独立标注。
- **模型**　2D U-Net 单类卵巢分割，可选保留最大三维连通域。
- **评估**　按完整体积划分训练和内部验证，报告 3D Dice、边界距离与空切片误检，并复核双专家在卵巢起止边界的差异。

## 项目结构

```text
ovary-segmentation/
├── model.py              # 2D U-Net
├── data_loader.py        # USOVA3D 影像、专家标注和原始网格
├── train.py              # 按体积划分、训练与选模
├── evaluate.py           # 逐体积计算重叠和边界指标
├── predict.py            # 导出三维卵巢掩码
├── review.py             # 双专家空切片分歧复核
├── visualize.py          # 按同一体积和层号生成图像与预测对照
├── results/              # 本次研究的指标表和绘图脚本
├── tests/                # 数据、模型和评估测试
└── README.md
```

## 快速开始

### 环境要求

已在 Windows、Python 3.9.21、PyTorch 2.6.0 CPU、NumPy 2.0.2 和 SciPy 1.13.1 下验证。

```bash
python -m pip install -r requirements.txt
```

### 数据准备

1. 从 USOVA3D 官方数据库申请并下载 `USOVA3DTraining_Set_2019.zip` 和 `USOVA3DTest_Set_2019.zip`，将原始压缩包放在同一个目录。脚本直接读取 ZIP 中的 VTK 文件。 [USOVA3D 数据库](https://usova3d.um.si/wordpress/index.php/usova3d-database/)
2. 将下方示例里的 `path/to/USOVA3D` 换成实际目录。默认使用标注者 1 的卵巢掩码，`--rater 2` 可切换到标注者 2。

### 训练模型

```bash
python train.py --data-dir "path/to/USOVA3D" --output-dir runs/baseline --rater 1 --seed 42 --epochs 10 --threads 6
```

每次训练使用新的输出目录。默认从有标注的 16 个体积中留出 4 个做内部验证，其余 12 个用于训练。完整体积的所有切片均参与评估。训练输出包括数据划分、配置、逐轮日志和最佳权重 `best.pt`。

### 评估与推理

```bash
python evaluate.py --data-dir "path/to/USOVA3D" --checkpoint runs/baseline/best.pt --split-file runs/baseline/split.json --output-dir runs/validation --keep-largest-component
python predict.py --data-dir "path/to/USOVA3D" --checkpoint runs/baseline/best.pt --output-dir runs/official_test --keep-largest-component
python review.py --data-dir "path/to/USOVA3D" --split-file runs/baseline/split.json --predictions-dir runs/validation/predictions --output runs/validation/rater_review.json
```

评估和推理可导出 NPZ 与 VTK 掩码。最大连通域用于每个体积预期只有一个卵巢的情形。复核脚本输出从 0 开始的 Z 层号，便于定位两位专家均判空的疑似误检和存在标注分歧的切片。官方测试包含 19 个影像体积，本地运行生成预测掩码。 [USOVA3D 划分与评估协议](https://www.mdpi.com/2076-3417/12/3/1246#sec2-applsci-12-01246)

## 实验结果

使用标注者 1 的轮廓进行训练，模型共训练 10 轮。按 4 个内部验证体积的平均 3D Dice 选择第 7 轮权重，以下比较保持二值化阈值为 0.5。标注者 2 用于同一批影像的对照复核。

| 指标 | 原始预测 | 最大三维连通域后处理 |
|------|---------:|-------------------:|
| 平均 3D Dice（标注者 1） | 0.8018 | 0.8099 |
| 平均 3D Dice（标注者 2） | 0.8107 | 0.8172 |
| 平均 HD95（标注者 1，体素坐标） | 32.52 | 24.62 |
| 标注者 1 判空且出现预测前景的切片 | 147/226（65.0%） | 42/226（18.6%） |
| 两位专家均判空且出现预测前景的切片 | 98 | 17 |

后处理后，标注者 1 判空但仍有预测前景的 42 张切片中，标注者 2 在 25 张上勾画了卵巢，其中 18 张的预测与其轮廓有重叠。复核时优先查看两位专家均判空的 17 张。 [逐体积评估表](results/validation_comparison.csv)

这 4 个体积同时用于选择权重，结果属于内部验证。空切片误检指空标注切片中出现任意预测前景体素。HD95 在原始体素索引空间计算。毫米边界距离及 mL 体积误差需要事先核实体素间距，可在评估时传入 `--spacing-mm-file`。

## 可视化结果

### 本项目的预测定位与切片复核

![本项目在 vol2 和 vol106 的逐层预测面积，分别标出 z=102 和 z=18](results/project_prediction_examples.png)

曲线取自本项目第 7 轮权重在两个内部验证体积上的预测，已应用最大三维连通域筛选。纵轴是该层预测的卵巢前景像素数，Z 层号从 0 开始。图中标出的两层与下列命令生成的配对图一一对应。

```bash
python -m pip install matplotlib==3.9.2
python visualize.py --data-dir "path/to/USOVA3D" --predictions-dir runs/validation/predictions --slice vol2:102 --slice vol106:18 --output runs/validation/examples.png
```

命令在本机把同一张切片的原始超声、双专家轮廓和模型预测并排显示。加入 `--profile-only` 可重绘上面的预测面积曲线。

### 训练曲线

![十轮训练损失及四个内部验证体积的平均三维 Dice，第七轮取得最高验证 Dice](training_curve.png)

训练损失为 BCE 与软 Dice 损失之和。右图按体积求 3D Dice 后取平均。 [训练记录](results/training_history.csv)

### 预测结果对比

![四个内部验证体积在最大三维连通域后处理前后的三维 Dice 和空切片误检率](prediction_results.png)

左图为预测掩码与标注者 1 掩码的重叠程度，右图为各体积空标注切片的误检比例。

可用 Matplotlib 3.9.2 运行 `python results/plot_results.py`，从两份指标表重绘图表。 [科学图表设计参考](https://doi.org/10.48550/arXiv.2609.00065)

## 临床意义

- **卵巢边界复核**　把逐层预测还原至原始三维网格，便于将轮廓与原始超声对照，查看卵巢起止层及跨层连续性。
- **体积定量研究**　在核实扫描的毫米间距后，可根据前景体素数及单个体素的物理体积计算卵巢体积，并与专家测量结果比较。
- **应用范围**　当前为研究用卵巢结构分割基线，性能证据限于 USOVA3D 的内部验证。卵泡实例计数、卵巢功能评估及临床使用均需要各自的验证。

## 参考文献

- Potočnik B, et al. Public database for validation of follicle detection algorithms on 3D ultrasound images of ovaries. *Computer Methods and Programs in Biomedicine*, 2020. [数据集论文](https://doi.org/10.1016/j.cmpb.2020.105621)
- Potočnik B, Šavc M. Deeply-supervised 3D convolutional neural networks for automated ovary and follicle detection from ultrasound volumes. *Applied Sciences*, 2022. [数据集划分与协议](https://doi.org/10.3390/app12031246)
- Ronneberger O, Fischer P, Brox T. U-Net: Convolutional Networks for Biomedical Image Segmentation. *MICCAI*, 2015. [U-Net 论文](https://arxiv.org/abs/1505.04597)

## 联系方式

- 作者　胡静怡
- 邮箱　HJY_academic@outlook.com
