import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, normalize
from sklearn.inspection import PartialDependenceDisplay
from xgboost.sklearn import XGBRegressor
import os
import shap

# 读取数据集
# data = pd.read_csv('selected_features_3.csv')
data = pd.read_csv('6.csv', encoding='gbk')
for col in data.columns:
    if any('%' in str(val) for val in data[col]):
        data[col] = data[col].str.replace('%', '').astype(float)
# data = pd.read_csv('666.csv')

# # 清理特征名称，去除空格和特殊字符
# feature_names = list(data.columns[:-1])  # 获取清理后的特征名称
# print(f"清理后的特征名称: {feature_names}")

# 提取自变量和因变量
X = data.iloc[:, :-1]  # 自变量，选择除最后一列以外的所有列
y = data.iloc[:, -1]  # 因变量，选择最后一列
# print(y)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=43)

# 使用XGBRegressor来包装XGBoost训练过程，使其符合sklearn接口规范
xgb_model = XGBRegressor(
    objective='reg:squarederror',
    eta=0.2,
    max_depth=7,
    gamma=0,
    subsample=0.6,
    colsample_bytree=0.5,
    eval_metric='rmse'
)
xgb_model.fit(X_train, y_train)  # 拟合模型

# 在测试集上进行预测
y_pred_test = xgb_model.predict(X_test)
# print(y_pred_test)

# 计算均方误差（MSE）
mse = mean_squared_error(y_test, y_pred_test)
print("均方误差 (MSE): %.4f" % mse)

# 计算决定系数（R^2）
test_r2 = r2_score(y_test, y_pred_test)
print("决定系数 (R^2): %.4f" % test_r2)

# 预测训练集数据
y_pred_train = xgb_model.predict(X_train)

# 计算训练集的均方误差（MSE）
train_mse = mean_squared_error(y_train, y_pred_train)
print("训练集均方误差 (MSE): %.8f" % train_mse)

# 计算训练集的决定系数（R^2）
train_r2 = r2_score(y_train, y_pred_train)
print("训练集决定系数 (R^2): %.8f" % train_r2)

# 计算SHAP值并绘制相关可视化
explainer = shap.Explainer(xgb_model)
shap_values = explainer.shap_values(X_test)

# 绘制SHAP值的摘要图（全局解释）
shap.summary_plot(shap_values, X_test, show=False)

# 获取当前轴对象
ax = plt.gca()

# 创建字体属性对象（这里设置为示例字体格式，你可按需调整）
font_prop = FontProperties(family='Arial', style='italic', weight='bold', size=12)

# 先设置固定的 y 轴刻度（这里按照默认情况设置，你可按需调整）
ax.set_yticks(ax.get_yticks())
# 调整左侧特征标签的字体格式
ax.set_yticklabels(ax.get_yticklabels(), fontproperties=font_prop)

# 先设置固定的 x 轴刻度（这里按照默认情况设置，你可按需调整）
ax.set_xticks(ax.get_xticks())
# 调整横坐标的字体格式
ax.set_xticklabels(ax.get_xticklabels(), fontproperties=font_prop)

# 设置坐标轴标题的字体大小
ax.set_xlabel(ax.get_xlabel(), fontsize=14, fontweight='bold')
ax.set_ylabel(ax.get_ylabel(), fontsize=14, fontweight='bold')

# 如果有图例，调整图例的字体大小
# legend = ax.legend(fontsize=12)  # 如果有图例，取消注释此行

# 调整右侧色彩条的字体大小
colorbar = ax.collections[0].colorbar  # 获取 colorbar 对象
if colorbar is not None:
    colorbar.ax.tick_params(labelsize=12)  # 设置 colorbar 标签字体大小
# plt.savefig('D:/pytharm/person/picture/pH-XGBoost-shap.png', dpi=600)
# 显示图像
plt.show()
"""
# 绘制SHAP值的依赖图（单个特征解释，示例展示第一个特征，你可按需循环展示多个）
feature_index = 0  # 选择第一个特征，可更改索引来选择其他特征展示
shap.dependence_plot(feature_index, shap_values, X_test, show=False)
plt.title(f"SHAP Dependence Plot for {feature_names[feature_index]}")
plt.xlabel(feature_names[feature_index])
plt.ylabel("SHAP value")

plt.show()
"""