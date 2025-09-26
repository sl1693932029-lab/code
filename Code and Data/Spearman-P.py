import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from matplotlib.colors import LinearSegmentedColormap, to_rgb, to_hex
import os
from matplotlib.font_manager import FontProperties

# plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

# 设置 Matplotlib 的全局字体为 Arial
plt.rcParams['font.family'] = 'Arial'

# 假设数据存储在名为 '22.csv' 的文件中
input_folder = r'D:\pytharm\person\自由基'
output_folder = r'D:\pytharm\pythonProject6\picture'

# 确保输出文件夹存在
if not os.path.exists(output_folder):
    os.makedirs(output_folder)

# 替换列名以支持上下标显示
# 请根据你的实际列名修改下方映射
column_rename = {
    'remove': "Degradation rate",
    'TOC(mg/L)': "DOC",
    'SUVA254': r'$\mathrm{SUVA}_{\mathrm{254}}$',
    'A260': r'$\mathrm{A}_{\mathrm{260}}$',
    'E2/E3': r'$\mathrm{E}_{\mathrm{2}}/\mathrm{E}_{\mathrm{3}}$',
    '1O2': r'$[^1\mathrm{O}_2]_{\mathrm{ss}}$',
    'OH': r'$\mathrm{[•OH]}_{\mathrm{ss}}$',
    'O2-': r'$[•\mathrm{O}_2⁻]_{\mathrm{ss}}$',
    '3DOM*': r'$[^3\mathrm{SOM*}]_{\mathrm{ss}}$'
}

# 获取文件夹中所有的CSV文件
csv_files = [f for f in os.listdir(input_folder) if f.endswith('.csv')]

# 遍历每个CSV文件
for csv_file in csv_files:
    # 构建完整的文件路径
    file_path = os.path.join(input_folder, csv_file)

    # 读取CSV数据
    df = pd.read_csv(file_path, encoding='gbk')  # 确保文件路径和编码正确

    # 重命名列
    df.rename(columns=column_rename, inplace=True)

    # 计算 Spearman 相关系数和 P 值
    corr_matrix, pval_matrix = df.corr(method='spearman'), df.corr(method=lambda x, y: spearmanr(x, y).pvalue)

    # 定义显著性星号
    def get_stars(p):
        if p <= 0.001:
            return '***'
        elif p <= 0.01:
            return '**'
        elif p <= 0.05:
            return '*'
        else:
            return ''

    # 创建星号矩阵
    stars_matrix = pval_matrix.applymap(get_stars)

    # 创建掩码，只保留下三角部分
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool), k=1)

    # 绘制热力图（不显示相关系数）
    plt.figure(figsize=(10, 8))
    ax = sns.heatmap(
        corr_matrix,
        mask=mask,  # 使用掩码
        annot=False,  # 不显示相关系数
        cmap='coolwarm',  # 使用红色蓝色调色板
        vmin=-1, vmax=1,  # 设置颜色范围
        center=0,
        square=True,
        linewidths=0.5,  # 添加网格线
        linecolor='white'  # 网格线颜色
    )

    # 设置颜色条刻度标签字体格式
    ax.collections[0].colorbar.ax.tick_params(labelsize=16, labelcolor='black', labelrotation=0, labelfontfamily='Arial')

    # 在热力图上叠加显著性星号
    for i in range(corr_matrix.shape[0]):
        for j in range(corr_matrix.shape[1]):
            if not mask[i, j]:  # 只在非掩码区域添加星号
                star = stars_matrix.iloc[i, j]
                if star:  # 只在有星号时添加
                    ax.text(j + 0.5, i + 0.5, star, ha='center', va='center', fontsize=20, color='lavender', fontname='Arial', weight='bold')

    # 设置X轴和Y轴标签字体格式
    plt.xticks(fontsize=16, fontweight='normal', rotation=45)
    plt.yticks(fontsize=16, fontweight='normal', rotation=0)

    # 添加显著性星号说明标签
    plt.figtext(0.5, 0, '* p≤0.05  ** p≤0.01  *** p≤0.001',
                ha='center', va='bottom', fontsize=20, fontname='Arial', color='black')

    # 设置标题字体格式
    # plt.title(f'Spearman Correlation Heatmap for {os.path.splitext(csv_file)[0]}', fontsize=16, fontweight='bold', fontname='Arial')

    # # 调整布局以避免重叠
    # plt.subplots_adjust(bottom=0.5)

    plt.tight_layout()

    # 保存为PNG格式
    # output_file = os.path.join(output_folder, f'Spearman_Correlation_Heatmap_{os.path.splitext(csv_file)[0]}.png')
    # plt.savefig(output_file, dpi=600, format='png')  # 使用 PNG 格式保存

    # 在窗口中显示图形（如果环境支持的话）
    plt.show()
    plt.close()



