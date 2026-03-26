# Alpha101 Quantitative Factor Research

本项目实现了基于 WorldQuant 101 的因子挖掘流程，并针对沪深 300 样本进行了深度优化。

## 📊 核心评价指标 (Key Metrics)

* **Sharpe Ratio**: **2.68** (In-sample)
* **Strategy**: Multi-factor Equal-weighted Pooling
* **Optimization**: 行业中性化 (Industry Neutralization), ICIR 因子筛选

## 因子质量分析 (Factor Quality)

通过对 78 个因子进行 ICIR 评估，筛选出表现最稳健的 Top 10 因子进行合成：

| 因子名称          | IC 均值   | Sharpe (ICIR) |
|:--------------|:--------|:--------------|
| **Alpha_97**  | 0.01203 | 1.99728       |
| **Alpha_101** | 0.01856 | 1.98076       |
| **Alpha_1**   | 0.01618 | 1.90225       |
| **Alpha_93**  | 0.00824 | 1.03278       |
| **Alpha_77**  | 0.00765 | 0.88044       |
| **Alpha_60**  | 0.00761 | 0.85786       |
| **Alpha_7**   | 0.00743 | 0.83504       |
| **Alpha_91**  | 0.00603 | 0.83294       |
| **Alpha_41**  | 0.00705 | 0.60362       |
| **Alpha_50**  | 0.00303 | 0.43663       |

## 📈 收益曲线展示 (Performance)

![Performance](performance_curve.png)

> *注：若图片无法显示，请确保运行 `backtest_results.py` 生成了该图片并保存在根目录。*

## 🛠 如何运行 (How to Run)

1. **获取数据**: `python feather-catch.py`
2. **生成因子**: `python generate_alphas.py`
3. **合成与评估**: `python evaluate_and_combine.py`
4. **回测可视化**: `python backtest_results.py`