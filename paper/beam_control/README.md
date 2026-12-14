# 基于神经 HJB 求解器的柔性长梁窄道运输随机控制研究

[阅读论文](基于神经HJB求解器的柔性长梁窄道运输随机控制研究.md) · [引用索引](引用索引.md) · [复算补充](复算补充.md)

## 定稿数据

论文共 21 页，含 29 篇文献。第 7.2 节总结开展研究前的三个问题，第 7.3 节单列展望。第 19 页图 D1、D2 分别给出固定行程与完整行程的反馈控制框图。两组神经 HJB 实验用式 (12) 的对数价值均方误差。固定行程的网络先构造原尺度价值，取对数计算误差，保留高斯解析积分。完整行程网络直接表示对数价值，选动作前还原尺度。控制目标决定 Bellman 标签，训练损失决定怎样逼近标签。直接策略网络属于独立对照。

| 正文位置 | 依据及数据 |
| --- | --- |
| 第 1–3 节 | 梁与通道见附录 A，价值网络与递推见式 (9)–(12) |
| 第 4 节，表 1、图 2–3 | unified/stats.csv、pairs.csv、trace_log.csv 与 logloss/ 各工况。路径编号 6216 从零计 |
| 第 5 节，表 2–3 | data/ 中的 paired.csv、fresh.csv、budget.csv 和 terms.csv，见 check_logic.py |
| 第 6.1 节，表 4、4a | 四维用 unified/grid6_inputs.npz 与 bounds4_six.csv，三档扰动与两档限幅共 24 项比较。64 维用 unified/bound64.csv |
| 第 6.2 节，表 5 | unified/dimensions.csv、dimension_savings.csv、dimension_change.csv，以 logdims/ 的三组训练与全阶评分复算 |
| 第 6.3–6.5 节，表 6–7 | data/ 中的 cal.csv、test*.csv、fine*.csv、time*.csv、recheck*.csv 与 four*.csv |
| 第 6.4 节，表 6a | terminals/ 中的六组复验，见 unified/terminals.csv 与 terminal_pairs.csv，按同一窗口和预测规则配对 |
| 附录 B，表 B1 | unified/hybrid.csv 与 loghybrid/，三种控制器在相同的 4,096 条路径上复测 |
| 附录 C，表 C1 | data/four*.csv 及 protocol/beam_four_protocol.md |

每次运输只有一条真实外部扰动路径。128、512 是每个候选动作或计划的在线预测样本数。表 3 不加首步价格，表 6 则分别校准。两表使用同一批冻结测试路径。表 7 使用另一批路径和另一套风险要求。表 4 中的原加权成本、表 3 的联合损失与表 6 的调节代价是不同的量。

## 用冻结数据复算

在仓库根目录运行 `python reproduction/verify.py`。Python 3.12 和 NumPy 2.x 即可完成核验。程序使用 [beam-data.zip](../../reproduction/beam-data.zip) 里的路径和本目录的 data、unified，在临时目录中重建表格并与定稿逐列比较。原文件不会被覆盖。

| 核验程序 | 用途 |
| --- | --- |
| check_unified.py | 重新生成四维基准、六工况及 64 维界限、维数变化、混合控制与配对区间 |
| ../../experiments/beam_budget_audit.py | 核对表 3 的十个配对区间和联合代价分解 |
| ../../reproduction/check_rollouts.py | 复算交叉对照、条件超限、调节强度与计时 |
| check_logic.py | 检查同一路径的成败互换、共同失败和低阶漏报 |
| check_logloss.py | 核验补充 S0 中新旧训练方案的对照 |
| check.py | 复查前期基准、质量门槛和风险等效检验。旧编号以[复算补充](复算补充.md)为准 |

## 完整实验

[历史归档](https://github.com/HeCaifu/Neural-HJB-Control/tree/codex/experiment-archive) 保留原始运行的相对目录。重新执行依赖旧批次的程序时，先按 manifest.csv 恢复所需文件。表 6a 的六组复验使用与表 B1 相同的三个冻结网络、4,096 条外部扰动及单线程 CPU。表 4a 使用 grid6 的原始汇总和 unified/grid6_inputs.npz。实验命令见复算补充 S0 和 S7。

## 排版

中俄正文由各自目录中的 build.py 转换为 XeLaTeX 源文件。在仓库根目录分别运行 `python paper/beam_control/build.py` 和 `python paper/beam_control/ru/build.py`，排版输入分别写入 tmp/pdfs/beamcontrol 和 tmp/pdfs/ru。进入对应目录，用 XeLaTeX 编译 main.tex。若需要重建中文 PDF 书签，从根目录运行 `python paper/beam_control/publish.py --symbols`。发布脚本使用 pypdf，图表脚本使用 ReportLab、Windows 微软雅黑和 Poppler。

中文排版使用宋体与微软雅黑，俄文排版使用 Times New Roman 与 Arial。定稿已包含矢量图与 Markdown 预览图。
