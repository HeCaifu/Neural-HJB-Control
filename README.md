# 基于神经 HJB 求解器的柔性长梁窄道运输随机控制研究

**Хэ Цайфу（何才夫） · МГУ имени М. В. Ломоносова · Факультет ВМК · 2026**

四个吊点悬挂一根柔性梁。通过狭窄通道时，控制器只能按段调整吊索张力。随机扰动会让梁发生弯曲，任一受监测截面越界一次，整趟运输就算失败。项目用仿真检验神经网络近似的后续代价能否帮助控制器提高通行成功率。

## 定稿与演示

| 语言 | 论文 | 正文与图表 | 演示文稿 | 投影版 |
| --- | --- | --- | --- | --- |
| 中文 | [论文 PDF](output/pdf/公式释义版/基于神经HJB求解器的柔性长梁窄道运输随机控制研究.pdf) | [Markdown](paper/beam_control/基于神经HJB求解器的柔性长梁窄道运输随机控制研究.md) | [PowerPoint](output/defense/ru22/Beam-HJB-ZH.pptx) | [PDF](output/defense/ru22/Beam-HJB-ZH.pdf) |
| Русский | [Статья, PDF](output/pdf/ru/Beam-HJB-Paper-RU.pdf) | [Текст и рисунки](paper/beam_control/ru/Beam-HJB-RU.md) | [Презентация](output/defense/ru22/Beam-HJB-RU.pptx) | [PDF](output/defense/ru22/Beam-HJB-RU.pdf) |

[数据与公式索引](paper/beam_control/README.md) · [复算补充](paper/beam_control/复算补充.md) · [参考文献索引](paper/beam_control/引用索引.md)

## 主要结果

两次实验从连续时间 Hamilton–Jacobi–Bellman 方程出发，按实际指令保持时间构造离散 Bellman 递推。网络学习价值函数。固定行程使用价值梯度搜索张力，完整行程则逐个比较候选动作。直接学习动作的策略网络作为独立对照。

- 在四维固定行程仿真中，神经反馈成功率高于截断 LQR 和确定性 MPC，低于两种随机 MPC。网格核验及高维对照见论文第 4、6 节。
- 统一完整行程的联合目标后，每个候选采用 128 个预测情景时，神经反馈比情景 MPC 多通过 186 趟。采用 512 个时少通过 35 趟，差异不显著，联合代价高 6.04%。两组对比各涉及 32,764 趟外部测试行程。
- 因此，实验没有支持神经 HJB 在两档预测样本数下均提高成功率的假设。结论限于本文的模型、控制器和比较条件。

## 从冻结数据复算

在仓库根目录用 Python 3.12 和 NumPy 2.x 执行以下命令。此过程在临时目录中完成，无需 GPU 或重新训练。

```sh
python -m pip install "numpy>=2,<3"
python reproduction/verify.py
```

[复算入口](reproduction/verify.py) 先核对 [数据包](reproduction/beam-data.zip) 的 SHA-256，再调用 6 个核验程序，最后逐列比较 11 张统一训练表。数据包只包含数值和运行记录。论文正文中的表格与对应文件见[复算说明](paper/beam_control/README.md)。

## 实验代码

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s experiments -p "test_*.py" -v
python experiments/compare.py --beam-logloss --help
```

- [实验入口](experiments/compare.py) 按参数分派实验。无参数会运行早期基准。
- [固定行程价值拟合](experiments/beam_logloss.py)、[维数对照](experiments/beam_logdims.py)和[短窗口混合控制](experiments/lift_hybrid.py)用于检验值函数近似、反馈维数及终端价值。
- [完整行程](experiments/beam_peak.py)、[情景 MPC](experiments/beam_same.py)、[交叉对照](experiments/beam_equal.py)和[四方法比较](experiments/beam_four.py)对应联合目标实验。部分程序依赖 Windows、NVIDIA 驱动、CUDA 版 PyTorch 及其 NVRTC 动态库。
- 部分重新训练和回放命令从指定的旧批次读取输入。先按下述清单恢复对应目录，重新训练时另选输出目录。复算定稿不依赖历史分支。

## 历史实验

[独立分支 codex/experiment-archive](https://github.com/HeCaifu/Neural-HJB-Control/tree/codex/experiment-archive) 收录未采用、提前停止及用于比较的历史运行，分为 18 个可独立解压的 ZIP。可在[文件清单](https://github.com/HeCaifu/Neural-HJB-Control/blob/codex/experiment-archive/manifest.csv)中按批次名查找对应包。大型可再生成输入单列在 [regenerate.csv](https://github.com/HeCaifu/Neural-HJB-Control/blob/codex/experiment-archive/regenerate.csv)。

只下载当前定稿和复算代码可使用以下命令。

```sh
git clone --single-branch --branch main https://github.com/HeCaifu/Neural-HJB-Control.git
```
