import pandas as pd
import numpy as np

# 1. 加载数据
data = pd.read_feather("data.feather").set_index(["symbol", "date"])
alphas = pd.read_feather("computed_alphas.feather")
if 'index' in alphas.columns:
    alphas = alphas.rename(columns={'level_0': 'symbol', 'level_1': 'date'})

if not isinstance(alphas.index, pd.MultiIndex):
    alphas = alphas.set_index(["symbol", "date"])


# 2. 行业+时间双重中性化
def robust_preprocess(df, data_df):
    df = df.copy()
    industry = data_df['industry'].reindex(df.index)

    def group_std(x):
        if x.std() == 0 or np.isnan(x.std()):
            return x - x.mean()
        return (x - x.mean()) / x.std()

    print("正在进行行业中性化与截面标准化...")
    processed_df = df.groupby(['date', industry]).transform(group_std)
    return processed_df


alphas_std = robust_preprocess(alphas, data)
alphas_std = alphas_std.fillna(0).replace([np.inf, -np.inf], 0)

# 3. 计算每日 IC 并得出每个因子的 Sharpe (ICIR)
next_return = data['return'].groupby(level='symbol').shift(-1)

print("-" * 30)
print("正在计算每个因子的 Sharpe 比率 (ICIR)...")


# 定义一个函数计算每日 IC
def get_daily_ic(df, returns):
    # 将因子和收益对齐
    combined = df.copy()
    combined['next_ret'] = returns

    # 按日期分组计算相关性
    def calc_corr(group):
        return group.drop(columns='next_ret').corrwith(group['next_ret'])

    return combined.groupby(level='date').apply(calc_corr)


# 计算每日 IC 序列 (这是一个 DataFrame，行是日期，列是因子名)
daily_ic = get_daily_ic(alphas_std, next_return)

# 计算 Sharpe Ratio (ICIR = IC均值 / IC标准差 * sqrt(252))
# 这是评价因子质量最核心的指标
factor_sharpe = np.sqrt(252) * daily_ic.mean() / daily_ic.std()

# 计算整体 IC (即你之前算的 ic_series)
ic_series = daily_ic.mean()

# 整理成评价表
factor_stats = pd.DataFrame({
    'IC': ic_series,
    'Sharpe(ICIR)': factor_sharpe
}).sort_values('Sharpe(ICIR)', ascending=False)

print("\n因子质量评价表 (Top 10):")
print(factor_stats.head(10))

# 4. 【因子合成：方向修正 + 优选 Top 10】
# 修正方向：根据 IC 的正负号
corrected_alphas = alphas_std * np.sign(ic_series)

# 选出 Sharpe (ICIR) 绝对值最大的前 10 个因子进行合成
# 这样合成出来的最终因子 Sharpe 通常最高
top_10_names = factor_sharpe.abs().nlargest(10).index
print(f"\n已选出 Sharpe 最稳健的 10 个因子进行合成: {list(top_10_names)}")

final_factor = corrected_alphas[top_10_names].mean(axis=1)

# 5. 保存结果
final_factor.reset_index().to_feather("final_submission_factor.feather")
print("-" * 30)
print("🎉 高夏普因子合成完毕：final_submission_factor.feather")