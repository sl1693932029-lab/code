import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

# 读取Excel数据
df = pd.read_csv('1.csv', encoding='gbk')  # 确保文件路径和编码正确

# 提取自变量和因变量
X = df.iloc[:, :-1]  # 自变量
y = df.iloc[:, -1]  # 因变量

# 将所有列转换为数值类型，无法转换的会变为NaN
df = df.apply(pd.to_numeric, errors='coerce')

# 打印包含 NaN 值的行（可选）
nan_rows = df[df.isna().any(axis=1)]
print("包含 NaN 值的行:\n", nan_rows)

# 计算所有自变量之间的Kendall相关系数矩阵
corr_matrix = df.corr(method='kendall')

# 绘制相关系数的热力图
plt.figure(figsize=(10, 8))
ax = sns.heatmap(data=corr_matrix.round(2),
                 cmap="Spectral",
                 annot=True,
                 linewidths=0,
                 annot_kws={"fontsize": 15, "fontname": "Arial", "fontweight": "normal"},
                 cbar_kws={"orientation": "vertical", "shrink": 1.0, "pad": 0.03, "extend": "neither"},
                 square=True)

# 修改字体大小和标签与轴的距离（可选）
plt.xticks(rotation=45, ha='right', fontsize=11, fontname='Arial', weight='normal')
plt.yticks(rotation=0, fontsize=11, fontname='Arial', weight='normal')  # 通常 y 轴标签不需要旋转
ax.xaxis.labelpad = 10  # 调整距离以适应您的需求
ax.yaxis.labelpad = 10

plt.tight_layout()
# plt.savefig('D:/pytharm/person/picture/Kendall-CTX.png', dpi=600)
# 保存为矢量图
# plt.savefig('D:/pytharm/person/picture/Kendall_Correlation_Heatmap-TC.sng', dpi=300, format='sng')  # 使用 SVG 格式保存
# 或者使用 PDF 格式：plt.savefig('Kendall_Correlation_Heatmap.pdf', format='pdf')

# 在窗口中显示图形（如果环境支持的话）
plt.show()



