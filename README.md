# 双下降：CIFAR-10 上模型容量与泛化误差的非单调关系

检验一个具体问题：把卷积网络的参数量从约一千扫到一百一十万，测试误差是否随容量单调下降？如果不是，「参数越多越容易过拟合」这条实践规则还成立吗？

## 实验设计

容量只沿一条轴变化——卷积宽度。深度、卷积核、归一化、优化器、epoch 预算全部固定，因此「参数量」是唯一自变量。

| 项目 | 取值 | 理由 |
|---|---|---|
| 宽度（首层通道数） | 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64 | 通道数为 w / 2w / 4w，参数量约 1.1k–1.15M |
| 训练样本 | 4,000（类均衡子集） | 把插值门槛移进可扫描的容量区间 |
| 测试样本 | 10,000（官方测试集） | 所有配置共用同一份，保证跨配置可比 |
| 优化器 | SGD，momentum 0.9 | 无 Nesterov |
| 学习率 | 0.05，余弦退火至 0 | 所有宽度一致 |
| 权重衰减 | 0 | L2 会收缩有效容量、抹平峰值 |
| 数据增强 | 无 | 增强会阻止训练误差压到零，峰值不可见 |
| 批量大小 / 精度 | 128 / AMP | — |
| 训练轮数 | 100 | 所有配置一致 |
| 随机种子 | 2 个 | 报告均值与标准差 |

每个 epoch 都记录训练与测试指标，因此「最终 epoch」与「最优 epoch（早停）」两条曲线可以并列，不需要额外训练。

另有样本数扫描（固定宽度 8，n = 500…16000）与 20% 标签噪声组，用于检验峰值位置随数据量移动、以及噪声是否抬高峰值。

## 代码结构

```
src/dd/
  data.py      CIFAR-10 加载、类均衡子集、固定测试集
  models.py    3 阶段 CNN，宽度可调（通道 w / 2w / 4w）
  train.py     训练循环、逐 epoch 记录、早停汇总
  run.py       三个阶段（width / samples / noise）+ CSV 台账与断点续跑
  analyze.py   汇总表、连表统计、出图
  render_html.py  把结果填入 HTML 模板并打印 PDF
tests/
  test_pipeline_stub.py  用桩替换 torch，验证台账、续跑、噪声注入、汇总与出图
kaggle/
  dd_cifar.ipynb          Kaggle 运行入口
```

## 关键实现说明

- **断点续跑**：每个配置完成即追加到 `results/runs.csv` 与 `results/curves.csv`，重跑同一阶段会按 `(exp, width, n_train, seed, tag, augment, weight_decay, noise)` 跳过已完成项。键里带 `weight_decay` 与 `noise` 是为了让正则化对照与不同噪声比例不会被误判为「已完成」。
- **输出可重定向**：`DD_OUT` 环境变量指定产物目录，默认是仓库根；用于代码包挂在只读路径时把结果写到可写目录。
- **标签噪声**：按嵌套 `Subset` 逐层解开索引后再翻转底层数据集的 target；`loaders()` 每次新建 CIFAR-10 实例，因此不会泄漏到别的 run。
- **AMP 兼容**：`torch.amp.GradScaler` 不可用时回退到 `torch.cuda.amp.GradScaler`；CPU 上不构造 CUDA 标量器。

## 依赖

`torch>=2.1`、`torchvision>=0.16`、`numpy`、`pandas`、`matplotlib`。入口为 `python -m dd.run --stage {width,samples,noise}`。

## 许可

MIT
