# HJB 神经网络求解器

这里有论文第 6 节的两个可复现实验。要先看结果，打开 `results.txt`。要逐段理解训练过程，打开 `HJB.ipynb`。原始 Notebook 保留了中文解释和论文实验输出，可以单独上传到 Google Colab，按顺序执行。运行不需要外部数据集。

## 运行

解压后进入包含 `hjb_solver.py` 的文件夹。在已有 Python 环境中安装依赖。已经有 NumPy 和 PyTorch 的 Colab 环境可以直接运行 Notebook。

```bash
python -m pip install -r requirements.txt
```

直接用随附的九组模型权重重新生成测试轨迹、评估成本并打印汇总。

```bash
python hjb_solver.py --eval
```

也可以从头训练。训练在内存中完成，不会覆盖随附权重。

```bash
python hjb_solver.py
```

只演示其中一组时，可以用下面两条命令中的任意一条。移除 `--eval` 可以只重新训练这一组。

```bash
python hjb_solver.py --case robot --eval
python hjb_solver.py --case bsde --eval
```

默认使用 CPU。若已安装支持 CUDA 的 PyTorch，可加 `--device cuda`。Notebook 则把设置单元中的 `use_cuda` 改为 `True`。随附结果使用 Python 3.12.13、PyTorch 2.14.1、NumPy 2.5.4 和单线程 CPU 生成。CUDA 路径未经本次测试。更换设备、版本或随机数生成方式后，数字可能略有变化。

## 按 PPT 页码找代码

| PPT | 问题 | Notebook 小节 | Python 函数 |
|---|---|---|---|
| 2–4、13 | 连续最优与离散基准如何计算 | 1、4 | `exact_value`、`exact_action`、`evaluate_robot` |
| 5 | 斜率反向的数学反例 | 最后的复述检查 | 图表使用论文式（10），这张图没有训练过程 |
| 6–7 | 如何通过 HJB 残差训练值函数 | 2 | `train_pinn`、`pinn_action` |
| 6–7 | 如何直接训练速度控制器 | 3、4 | `train_direct`、`run_robot` |
| 8–10、14 | 百维问题的基准、训练与闭环测试 | 5–7 | `radial_reference`、`train_bsde`、`evaluate_bsde` |
| 11、15 | 固定网络，改变指令更新次数 | 8 | `refresh_test` |

## 如何单独查询机器人指令

在脚本所在目录启动 Python。下面的例子比较两种网络在起点给出的指令。PINN 需要自动微分，因此请保留梯度计算能力。

```python
import torch
import hjb_solver as hjb

weights = torch.load("hjb_cpu.pt", map_location="cpu", weights_only=True)
pinn = hjb.mlp(32)
direct = hjb.mlp(24)
pinn.load_state_dict(weights["pinn"][11])
direct.load_state_dict(weights["direct"][11])
pinn.eval()
direct.eval()
t = torch.tensor([[0.0]])
x = torch.tensor([[1.0]])
print("解析速度", hjb.exact_action(t, x).item())
print("成本预测", hjb.pinn_value(pinn, t, x).item())
print("PINN 速度", hjb.pinn_action(pinn, t, x).item())
print("直接策略速度", hjb.direct_action(direct, t, x).item())
```

## 对照论文结果

- 在机器人算例中，`PINN` 用值函数对位置的负导数给出控制。`direct` 直接学习速度。对三个训练种子 11、23、37 分别测试，取平均。PPT 第 7 页的期望成本等于 20 步最优基准加上式（17）的配方超额，和 Notebook 的有限样本直接均值 MC 会有抽样差异。
- 百维算例有旋转对称性，网络学习径向系数。训练还估计初始值 `y0`。初值相对误差以最优成本为分母。闭环节省比例以零控制成本减最优成本为分母。这两个指标不能直接相减。
- 主实验使用 32,768 条测试轨迹。频率对照固定训练种子 11 对应的网络，另用 8,192 条轨迹，每条轨迹的细步噪声合并得到不同粗细的网格。这里 20、40、80 表示每次任务内的指令更新次数。± 表示固定权重下近似 95% 置信区间的半宽。
- 适用范围为论文中的仿真模型。这里没有真实机器人硬件接口，百维算法也依赖本算例的对称性。

