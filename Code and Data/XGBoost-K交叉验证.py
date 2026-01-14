import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, KFold
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, normalize
from xgboost.sklearn import XGBRegressor
import os
import joblib  # 导入joblib用于保存模型

# 读取数据集
data = pd.read_csv('6.csv', encoding='gbk')
for col in data.columns:
    if any('%' in str(val) for val in data[col]):
        data[col] = data[col].str.replace('%', '').astype(float)

# 清理特征名称，去除空格和特殊字符
feature_names = list(data.columns[:-1])  # 获取清理后的特征名称
print(f"清理后的特征名称: {feature_names}")

# 提取自变量和因变量
X = data.iloc[:, :-1]  # 自变量，选择除最后一列以外的所有列
y = data.iloc[:, -1]  # 因变量，选择最后一列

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

# 10折交叉验证
cv_results = cross_validate(xgb_model, X_train, y_train, cv=10, scoring=['neg_mean_squared_error', 'r2'])
cv_rmse_scores = np.sqrt(-cv_results['test_neg_mean_squared_error'])
cv_r2_scores = cv_results['test_r2']

print("10折交叉验证的均方误差 (MSE):", cv_rmse_scores)
print("10折交叉验证的平均均方误差 (MSE): %.4f" % np.mean(cv_rmse_scores))
print("10折交叉验证的标准差 (MSE): %.4f" % np.std(cv_rmse_scores))

print("10折交叉验证的决定系数 (R²):", cv_r2_scores)
print("10折交叉验证的平均决定系数 (R²): %.4f" % np.mean(cv_r2_scores))
print("10折交叉验证的标准差 (R²): %.4f" % np.std(cv_r2_scores))

# 拟合模型
xgb_model.fit(X_train, y_train)

# 在测试集上进行预测
y_pred_test = xgb_model.predict(X_test)

# 计算均方误差（MSE）
mse = mean_squared_error(y_test, y_pred_test)
print("测试集均方误差 (MSE): %.4f" % mse)

# 计算决定系数（R²）
test_r2 = r2_score(y_test, y_pred_test)
print("测试集决定系数 (R²): %.4f" % test_r2)

# 预测训练集数据
y_pred_train = xgb_model.predict(X_train)

# 计算训练集的均方误差（MSE）
train_mse = mean_squared_error(y_train, y_pred_train)
print("训练集均方误差 (MSE): %.8f" % train_mse)

# 计算训练集的决定系数（R²）
train_r2 = r2_score(y_train, y_pred_train)
print("训练集决定系数 (R²): %.8f" % train_r2)

# # 保存模型
# model_load_path = "D:\\pytharm\\person\\xgb_model.joblib"
# joblib.dump(xgb_model, model_load_path)
# print(f"模型已保存到 {model_load_path}")


# K折交叉验证
kfold = KFold(n_splits=10, shuffle=True, random_state=43)
cv_mse = -cross_val_score(xgb_model, X, y, cv=kfold, scoring='neg_mean_squared_error')
cv_rmse = np.sqrt(cv_mse)
cv_r2 = cross_val_score(xgb_model, X, y, cv=kfold, scoring='r2')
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
# plt.title('K-Fold Cross-Validation RMSE', fontdict={'fontsize': 28, 'fontweight': 'bold', 'color': 'black', 'family': 'Arial'})
plt.ylabel('RMSE', fontname='Arial', fontdict={'fontsize': 28, 'fontweight': 'normal', 'color': 'black'})
plt.xticks(fontsize=26, fontname='Arial')
plt.yticks(fontsize=26, fontname='Arial')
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
plt.savefig(r"D:\pytharm\person\picture\K-fold-XGBoost.png", dpi=600)
plt.show()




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
