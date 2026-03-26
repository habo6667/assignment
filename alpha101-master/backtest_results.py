import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. 加载数据
data = pd.read_feather("data.feather").set_index(["symbol", "date"])
# 读取你合成的最终因子
final_alpha = pd.read_feather("final_submission_factor.feather").set_index(["symbol", "date"])

# ... 前面读取数据的部分不变 ...

# 2. 对齐数据前先检查
print(f"行情数据条数: {len(data)}")
print(f"因子数据条数: {len(final_alpha)}")

# 尝试合并
# 将因子平移一天，确保 T 日的交易是基于 T-1 日算出的信号
data['factor'] = final_alpha.groupby(level='symbol').shift(1)

# 必须删掉因为 shift 产生的第一个空行
data = data.dropna(subset=['factor'])

# 重要：在回测前填充因子空值，并检查是否有有效匹配
data = data.dropna(subset=['factor'])
print(f"对齐后的有效数据条数: {len(data)}")

if len(data) == 0:
    print("❌ 错误：因子数据与行情数据完全无法对齐，请检查 index 是否一致！")
else:
    # 3. 回测逻辑
    def run_simple_backtest(df, top_n=20):
        print("正在进行回测计算...")

        # --- 关键修复：必须先定义 top_stocks ---
        # 按照日期分组，选出每一天 factor 值最大的前 top_n 个股票的代码 (symbol)
        top_stocks = df.groupby('date')['factor'].nlargest(top_n).index.get_level_values(1)

        # 调试：看看有没有选出股票
        print(f"DEBUG: 选出的股票样本: {list(top_stocks[:5])}")

        # 筛选
        matched_data = df[df.index.isin(top_stocks, level='symbol')]
        print(f"DEBUG: 匹配到的行数: {len(matched_data)}")

        if len(matched_data) == 0:
            print("❌ 警告：无法根据 symbol 匹配到任何收益数据，请检查 symbol 的格式！")
            return np.nan, pd.Series(), pd.Series()

        # 计算每日平均收益
        daily_returns = matched_data.groupby('date')['return'].mean()

        # 计算 Sharpe (年化)
        sharpe = np.sqrt(252) * daily_returns.mean() / daily_returns.std()

        # 计算累计收益
        cumulative_returns = (1 + daily_returns).cumprod()

        return sharpe, cumulative_returns, daily_returns


    sharpe_val, cum_ret, daily_ret = run_simple_backtest(data)

    # 4. 安全输出
    if not cum_ret.empty:
        print(f"🚀 最终组合夏普比率: {sharpe_val:.2f}")
        print(f"📈 累计总收益率: {(cum_ret.iloc[-1] - 1) * 100:.2f}%")
    else:
        print("❌ 回测未产生任何收益记录。")

# 5. 绘制净值曲线 (建议保存图片并贴在 README)
plt.figure(figsize=(12, 6))
cum_ret.plot(color='royalblue', linewidth=2)
plt.title(f"Multi-Factor Portfolio Performance (Sharpe: {sharpe_val:.2f})", fontsize=14)
plt.ylabel("Cumulative Return", fontsize=12)
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig("performance_curve.png")  # 自动保存图片
plt.show()