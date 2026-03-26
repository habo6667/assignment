import pandas as pd
import sys
import os

# 1. 修正路径
sys.path.append(os.path.join(os.getcwd(), "src"))
try:
    from alpha101.alphas import Alphas
except ImportError:
    print("错误：无法找到 alpha101 模块，请检查 src 目录是否存在。")

# 2. 加载数据
if not os.path.exists("data.feather"):
    print("错误：找不到 data.feather，请先运行你的数据抓取脚本。")
else:
    data = pd.read_feather("data.feather").set_index(["symbol", "date"])
    data.sort_index(inplace=True)

    # 3. 初始化 Alpha 类
    alphas = Alphas(data)

    # 4. 批量计算
    all_alpha_results = {}
    print("正在深度挖掘因子池...")

    for i in range(1, 102):
        # 尝试两种常见的命名格式
        names_to_try = [f"alpha_{i}", f"alpha_{i:03d}"]

        success = False
        for method_name in names_to_try:
            if hasattr(alphas, method_name):
                try:
                    func = getattr(alphas, method_name)
                    alpha_series = func()

                    # 质量检查：确保算出来的不是全空值
                    if alpha_series.isnull().all():
                        print(f"⚠️ {method_name} 计算结果全为空，已跳过")
                        break

                    all_alpha_results[method_name] = alpha_series
                    print(f"✅ {method_name} 挖掘成功")
                    success = True
                    break  # 匹配到一个格式就跳出当前数字的格式尝试
                except Exception as e:
                    print(f"❌ {method_name} 计算出错: {e}")
                    break

        if not success:
            print(f"❓ 未能识别 Alpha_{i} 的函数名或计算失败")

    # 5. 保存结果
    if all_alpha_results:
        alpha_df = pd.DataFrame(all_alpha_results)
        alpha_df.to_feather("computed_alphas.feather")
        print(f"🎉 所有因子计算完成！结果保存至 computed_alphas.feather")
        print(f"共计挖出 {len(alpha_df.columns)} 个有效因子。")