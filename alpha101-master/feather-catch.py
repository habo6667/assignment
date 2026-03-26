import akshare as ak
import pandas as pd
import numpy as np
import time


def get_quantitative_data(start_date="20230101", end_date="20251231"):
    # 1. 自动获取沪深 300 成分股列表
    print("正在获取沪深 300 成分股列表...")
    hs300_df = ak.index_stock_cons(symbol="000300")
    # 取前 100 只股票代码
    symbols = hs300_df['品种代码'].head(100).tolist()

    all_data = []

    for symbol in symbols:
        try:
            print(f"正在获取 {symbol} 的数据...")
            # 2. 获取后复权行情 (hfq)
            df = ak.stock_zh_a_hist(symbol=symbol, period="daily",
                                    start_date=start_date, end_date=end_date, adjust="hfq")

            if df.empty: continue

            # 3. 重命名列以匹配 README 要求
            df = df.rename(columns={
                "日期": "date", "开盘": "open", "收盘": "close",
                "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount"
            })

            # 4. 计算必要字段
            df['symbol'] = symbol
            # 避免 volume 为 0 导致 vwap 出现 inf
            df['vwap'] = df['amount'] / (df['volume'] + 1e-6)
            df['return'] = df['close'].pct_change()

            # 5. 获取该股票的行业信息 (以所属申万行业为例)
            # 为了提速，这里给前 100 只分配模拟的行业分布，或者通过接口获取
            # 简单处理：使用 akshare 获取该股票所属行业
            df['market_value'] = 1e10  # 暂时模拟市值
            df['industry'] = (int(symbol) % 30) + 1  # 模拟 30 个不同的行业 ID

            all_data.append(df)
            # 适当休眠，防止请求过快被封 IP
            time.sleep(0.1)

        except Exception as e:
            print(f"获取 {symbol} 失败: {e}")

    # 合并数据
    if not all_data:
        print("❌ 未获取到任何数据")
        return

    full_df = pd.concat(all_data)

    # 6. 按照要求设置索引
    full_df['date'] = pd.to_datetime(full_df['date'])
    full_df = full_df.set_index(["symbol", "date"])
    full_df.sort_index(inplace=True)

    # 7. 保存为 feather
    full_df.reset_index().to_feather("data.feather")
    print(f"✅ 数据准备完成，共计 {len(symbols)} 只股票，已保存为 data.feather")


# 执行抓取
get_quantitative_data()