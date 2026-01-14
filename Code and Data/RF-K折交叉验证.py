import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from ailearn.utils import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_validate, KFold
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, KFold
from sklearn.metrics import mean_squared_error, r2_score
# 读取数据集
data = pd.read_csv('6.csv', encoding='gbk')

# 提取自变量和因变量
X = data.iloc[:, :-1]  # 自变量，选择除最后一列以外的所有列
y = data.iloc[:, -1]   # 因变量，选择最后一列

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=25)

# 创建随机森林回归模型
rf = RandomForestRegressor(
    n_estimators=600,
    max_depth=30,
    min_samples_split=2,
    min_samples_leaf=1,
    max_features="sqrt",
    max_leaf_nodes=800,
    min_impurity_decrease=0.00001,
    random_state=42,
    max_samples=0.8,
    ccp_alpha=0
)

# 拟合模型
rf.fit(X_train, y_train)

# 预测测试集数据
y_pred_test_rf = rf.predict(X_test)
# 预测训练集数据
y_pred_train_rf = rf.predict(X_train)

# 计算均方误差（MSE）
test_mse_rf = mean_squared_error(y_test, y_pred_test_rf)
print("随机森林 测试集均方误差 (MSE): %.4f" % test_mse_rf)

# 计算决定系数（R^2）
test_r2_rf = r2_score(y_test, y_pred_test_rf)
print("随机森林 测试集决定系数 (R^2): %.4f" % test_r2_rf)

# 计算训练集的均方误差（MSE）
train_mse_rf = mean_squared_error(y_train, y_pred_train_rf)
print("随机森林 训练集均方误差 (MSE): %.4f" % train_mse_rf)

# 计算训练集的决定系数（R^2）
train_r2_rf = r2_score(y_train, y_pred_train_rf)
print("随机森林 训练集决定系数 (R^2): %.4f" % train_r2_rf)



# K折交叉验证
kfold = KFold(n_splits=10, shuffle=True, random_state=43)
cv_mse = -cross_val_score(rf, X, y, cv=kfold, scoring='neg_mean_squared_error')
cv_rmse = np.sqrt(cv_mse)
cv_r2 = cross_val_score(rf, X, y, cv=kfold, scoring='r2')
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
plt.savefig(r"D:\pytharm\person\picture\K-fold-RF.png", dpi=600)
plt.show()




# # 10折交叉验证
# cv_results_rf = cross_validate(rf, X_train, y_train, cv=10, scoring=['neg_mean_squared_error', 'r2'])
# cv_rmse_scores_rf = np.sqrt(-cv_results_rf['test_neg_mean_squared_error'])
# cv_r2_scores_rf = cv_results_rf['test_r2']
#
# print("随机森林 10折交叉验证的均方误差 (MSE):", cv_rmse_scores_rf)
# print("随机森林 10折交叉验证的平均均方误差 (MSE): %.4f" % np.mean(cv_rmse_scores_rf))
# print("随机森林 10折交叉验证的标准差 (MSE): %.4f" % np.std(cv_rmse_scores_rf))
#
# print("随机森林 10折交叉验证的决定系数 (R²):", cv_r2_scores_rf)
# print("随机森林 10折交叉验证的平均决定系数 (R²): %.4f" % np.mean(cv_r2_scores_rf))
# print("随机森林 10折交叉验证的标准差 (R²): %.4f" % np.std(cv_r2_scores_rf))
#
# # 可视化交叉验证结果
# plt.figure(figsize=(14, 6))
#
# # MSE 可视化
# plt.subplot(1, 2, 1)
# sns.barplot(x=np.arange(1, 11), y=cv_rmse_scores_rf, color='skyblue')
# plt.axhline(y=np.mean(cv_rmse_scores_rf), color='red', linestyle='--', label=f'Mean RMSE: {np.mean(cv_rmse_scores_rf):.4f}')
# plt.title('随机森林 10-Fold Cross Validation RMSE Scores')
# plt.xlabel('Fold')
# plt.ylabel('RMSE')
# plt.legend()
#
# # R² 可视化
# plt.subplot(1, 2, 2)
# sns.barplot(x=np.arange(1, 11), y=cv_r2_scores_rf, color='lightgreen')
# plt.axhline(y=np.mean(cv_r2_scores_rf), color='orange', linestyle='--', label=f'Mean R²: {np.mean(cv_r2_scores_rf):.4f}')
# plt.title('随机森林 10-Fold Cross Validation R² Scores')
# plt.xlabel('Fold')
# plt.ylabel('R²')
# plt.legend()
#
# plt.tight_layout()
# plt.show()



