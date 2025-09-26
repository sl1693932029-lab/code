import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# 设置全局字体为 Arial
plt.rcParams['font.family'] = 'Arial'

def calculate_vif(X):
    """
    计算每个输入特征的方差膨胀因子（VIF）
    """
    X_scaled = StandardScaler().fit_transform(X)
    vif_data = pd.DataFrame()
    vif_data['Feature'] = X.columns
    vif_data['VIF'] = [variance_inflation_factor(X_scaled, i) for i in range(X.shape[1])]
    return vif_data.sort_values(by='VIF', ascending=True).reset_index(drop=True)

def plot_vif(vif_df):
    """
    绘制 VIF 水平条形图
    """
    # 显式设置图表字体（可选，因已全局设置）
    plt.figure(figsize=(11, 8)) # , fontfamily='Arial')

    # 自定义特征名格式，使用 \mathrm{} 确保数学模式下为正体
    feature_names_map = {
        'E2/E3': r'$\mathrm{E}_{2}/\mathrm{E}_{3}$',
        'BIX': "BIX",
        'SUVA254': r'$\mathrm{SUVA}_{254}$',
        'TOC(mg/L)': "DOC",  # 确保CSV中的列名与此键匹配
        'light intensity(lux)': "Light",  # 改进格式
        'VEA (ev)': "VEA",
        'Egap (ev)': r'$\mathrm{E}_{\mathrm{gap}}$',
        'Time(min)': "Time"
    }
    # 检查数据集中的特征名称
    print("数据集中的特征名称:", list(vif_df['Feature']))

    # 映射特征名称
    vif_df['Formatted Feature'] = vif_df['Feature'].map(feature_names_map)

    # 确保所有特征名称都被成功映射
    if vif_df['Formatted Feature'].isnull().any():
        missing_features = vif_df[vif_df['Formatted Feature'].isnull()]['Feature']
        raise ValueError(f"以下特征名称未在映射中找到: {list(missing_features)}")

    # 使用 Seaborn 的 color palette
    colors = sns.color_palette("coolwarm", len(vif_df))

    bars = plt.barh(vif_df['Formatted Feature'], vif_df['VIF'], color=colors)

    # 添加注释
    for bar in bars:
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height() / 2, round(width, 2), ha='left', va='center', fontsize=16,
                 color='black', fontweight='normal')


    # 设置 y 轴标签 (fontname 参数因全局设置可省略，但保留以明确意图)
    plt.yticks(ticks=vif_df.index, labels=vif_df['Formatted Feature'], fontsize=24, fontname='Arial', weight='normal')
    plt.xticks(fontsize=24, fontname='Arial', weight='normal')
    plt.xlabel('Variance Inflation Factor (VIF)', fontsize=28, fontname='Arial', fontweight='normal')
    # plt.title('Variance Inflation Factor (VIF) of Each Feature (Sorted by VIF Ascending)', fontsize=16, fontweight='bold')
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(r"D:\pytharm\person\picture\VIF.png", dpi=600)
    plt.show()

if __name__ == "__main__":
    filepath = '6.csv'  # 替换为你的文件路径
    data = pd.read_csv(filepath)

    # 保留数值型列，并清除 NaN 和 Inf
    data = data.select_dtypes(include=[np.number])
    data = data.replace([np.inf, -np.inf], np.nan).dropna()

    vif_result = calculate_vif(data)
    print(vif_result)

    # 可视化 VIF
    plot_vif(vif_result)




