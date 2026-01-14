import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_validate, GridSearchCV, RandomizedSearchCV
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, KFold
from sklearn.metrics import mean_squared_error, r2_score
# 读取数据集
data = pd.read_csv('6.csv', encoding='gbk')

# 获取特征名称
feature_names = data.columns[:-1]

# 提取自变量和因变量
X = data.iloc[:, :-1]  # 自变量，选择除最后一列以外的所有列
y = data.iloc[:, -1]   # 因变量，选择最后一列

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=43)

# 创建决策树回归模型
regr_2 = DecisionTreeRegressor(
    splitter='best',
    max_depth=20,
    min_samples_split=2,
    min_samples_leaf=2,
    min_weight_fraction_leaf=0.0001,
    max_features=None,
    random_state=42,
    max_leaf_nodes=None
)

# 拟合模型
regr_2.fit(X_train, y_train)

# 预测测试集数据
y_pred_test = regr_2.predict(X_test)
# 预测训练集数据
y_pred_train = regr_2.predict(X_train)

# 计算均方误差（MSE）
test_mse = mean_squared_error(y_test, y_pred_test)
print("测试集均方误差 (MSE): %.4f" % test_mse)

# 计算决定系数（R^2）
test_r2 = r2_score(y_test, y_pred_test)
print("测试集决定系数 (R^2): %.4f" % test_r2)

# 计算训练集的均方误差（MSE）
train_mse = mean_squared_error(y_train, y_pred_train)
print("训练集均方误差 (MSE): %.4f" % train_mse)

# 计算训练集的决定系数（R^2）
train_r2 = r2_score(y_train, y_pred_train)
print("训练集决定系数 (R^2): %.4f" % train_r2)




# K折交叉验证
kfold = KFold(n_splits=10, shuffle=True, random_state=43)
cv_mse = -cross_val_score(regr_2, X, y, cv=kfold, scoring='neg_mean_squared_error')
cv_rmse = np.sqrt(cv_mse)
cv_r2 = cross_val_score(regr_2, X, y, cv=kfold, scoring='r2')
print(f"K折交叉验证均方误差 (RMSE): {cv_rmse}")
print(f"K折交叉验证决定系数 (R^2): {cv_r2}")
print(f"K折交叉验证均方误差均值: {cv_rmse.mean():.4f}")
print(f"K折交叉验证决定系数均值: {cv_r2.mean():.4f}")

# 可视化K折交叉验证结果
plt.figure(figsize=(14, 6))

# RMSE 可视化
plt.subplot(1, 2, 1)
colors_mse = sns.color_palette("PuBuGn", n_colors=kfold.get_n_splits())
sns.barplot(x=np.arange(1, kfold.get_n_splits() + 1), y=cv_rmse, palette=colors_mse)
plt.axhline(y=np.mean(cv_rmse), color='lightsteelblue', linestyle='--')
# plt.title('K-Fold Cross-Validation RMSE', fontdict={'fontsize': 28, 'fontweight': 'normal', 'color': 'black', 'family': 'Arial'})
plt.ylabel('RMSE', fontname='Arial', fontdict={'fontsize': 28, 'fontweight': 'normal', 'color': 'black'})
plt.xticks(fontsize=26,  fontname='Arial')
plt.yticks(fontsize=26, fontname='Arial')

# # --- 主要修改点 1: 调整 ticks 位置以改善对齐 ---
# # 原来是 x_tick_positions = np.arange(1, kfold.get_n_splits() + 1)
# # 现在向右移动 0.5 个单位，使标签末尾大致对准柱子右边缘
# x_tick_positions = np.arange(1, kfold.get_n_splits() + 1) + 0.5
# x_labels_rmse = [f"{i}-fold" for i in range(1, kfold.get_n_splits() + 1)]
#
# # ha='right' 使标签末尾对齐到调整后的 ticks 位置
# plt.xticks(ticks=x_tick_positions, labels=x_labels_rmse, fontsize=26, rotation=45, fontname='Arial', ha='right')
# # --- 主要修改点结束 ---

ymin, ymax = plt.ylim()
plt.ylim(ymin, ymax + (ymax - ymin) * 0.15)
plt.text(0.02, 0.97, f'Mean: {np.mean(cv_rmse):.2f}', transform=plt.gca().transAxes,
         fontsize=26, fontname='Arial', color='lightsteelblue', verticalalignment='top')

# R² 可视化
plt.subplot(1, 2, 2)
colors_r2 = sns.color_palette("YlGnBu", n_colors=kfold.get_n_splits())
sns.barplot(x=np.arange(1, kfold.get_n_splits() + 1), y=cv_r2, palette=colors_r2)
plt.axhline(y=np.mean(cv_r2), color='skyblue', linestyle='--')
# plt.title('K-Fold Cross-Validation R²', fontdict={'fontsize': 28, 'fontweight': 'bold', 'color': 'black', 'family': 'Arial'})
plt.ylabel('R²', fontname='Arial', fontdict={'fontsize': 28, 'fontweight': 'normal', 'color': 'black'})
plt.xticks(fontsize=26, fontname='Arial')
plt.yticks(fontsize=26, fontname='Arial')
ymin, ymax = plt.ylim()
plt.ylim(ymin, ymax + (ymax - ymin) * 0.15)
plt.text(0.02, 0.97, f'Mean: {np.mean(cv_r2):.2f}', transform=plt.gca().transAxes,
         fontsize=26, fontname='Arial', color='skyblue', verticalalignment='top')

plt.tight_layout()
plt.savefig(r"D:\pytharm\person\picture\K-fold-DT.png", dpi=600)
plt.show()




# # 使用梯度提升回归模型进行10折交叉验证
# xgb_model = GradientBoostingRegressor(random_state=42)
#
# # 10折交叉验证
# cv_results = cross_validate(xgb_model, X_train, y_train, cv=10, scoring=['neg_mean_squared_error', 'r2'])
# cv_rmse_scores = np.sqrt(-cv_results['test_neg_mean_squared_error'])
# cv_r2_scores = cv_results['test_r2']
#
# print("10折交叉验证的均方误差 (MSE):", cv_rmse_scores)
# print("10折交叉验证的平均均方误差 (MSE): %.4f" % np.mean(cv_rmse_scores))
# print("10折交叉验证的标准差 (MSE): %.4f" % np.std(cv_rmse_scores))
#
# print("10折交叉验证的决定系数 (R²):", cv_r2_scores)
# print("10折交叉验证的平均决定系数 (R²): %.4f" % np.mean(cv_r2_scores))
# print("10折交叉验证的标准差 (R²): %.4f" % np.std(cv_r2_scores))
#
# # 拟合模型
# xgb_model.fit(X_train, y_train)
#
# # 在测试集上进行预测
# y_pred_test_xgb = xgb_model.predict(X_test)
#
# # 计算均方误差（MSE）
# mse_xgb = mean_squared_error(y_test, y_pred_test_xgb)
# print("测试集均方误差 (MSE) for XGB: %.4f" % mse_xgb)
#
# # 计算决定系数（R²）
# test_r2_xgb = r2_score(y_test, y_pred_test_xgb)
# print("测试集决定系数 (R²) for XGB: %.4f" % test_r2_xgb)
#
# # 可视化交叉验证结果
# plt.figure(figsize=(14, 6))
#
# # MSE 可视化
# plt.subplot(1, 2, 1)
# sns.barplot(x=np.arange(1, 11), y=cv_rmse_scores, color='skyblue')
# plt.axhline(y=np.mean(cv_rmse_scores), color='red', linestyle='--', label=f'Mean RMSE: {np.mean(cv_rmse_scores):.4f}')
# plt.title('10-Fold Cross Validation RMSE Scores')
# plt.xlabel('Fold')
# plt.ylabel('RMSE')
# plt.legend()
#
# # R² 可视化
# plt.subplot(1, 2, 2)
# sns.barplot(x=np.arange(1, 11), y=cv_r2_scores, color='lightgreen')
# plt.axhline(y=np.mean(cv_r2_scores), color='orange', linestyle='--', label=f'Mean R²: {np.mean(cv_r2_scores):.4f}')
# plt.title('10-Fold Cross Validation R² Scores')
# plt.xlabel('Fold')
# plt.ylabel('R²')
# plt.legend()
#
# plt.tight_layout()
# plt.show()



