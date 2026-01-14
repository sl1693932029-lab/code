import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split, cross_validate, GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.impute import SimpleImputer
import warnings
from sklearn.model_selection import train_test_split, cross_val_score, cross_validate, KFold
from sklearn.metrics import mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# 读取数据集
data = pd.read_csv('6.csv', encoding='gbk')

# 提取自变量和因变量
X = data.iloc[:, :-1]  # 自变量，选择除最后一列以外的所有列
y = data.iloc[:, -1]   # 因变量，选择最后一列

# 处理缺失值
imputer = SimpleImputer(strategy='mean')
X = imputer.fit_transform(X)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=40)

# 数据归一化
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 创建人工神经网络模型对象
ann_model = MLPRegressor(hidden_layer_sizes=(1000, 1000), activation='relu', solver='adam', random_state=43)

# 定义参数网格
param_grid = {
    'hidden_layer_sizes': [(10,), (50,), (100,), (10, 10), (50, 50)],  # 隐藏层节点数
    'activation': ['relu', 'tanh'],                                   # 激活函数
    'solver': ['adam', 'sgd'],                                       # 优化算法
    'alpha': [0.0001, 0.001, 0.01],                                  # 正则化参数
    'learning_rate': ['constant', 'adaptive'],                       # 学习率策略
    'max_iter': [100, 200, 300]                                     # 最大迭代次数
}

# 使用网格搜索来寻找最佳参数
grid_search = GridSearchCV(estimator=ann_model, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)
grid_search.fit(X_train, y_train)

# 输出最佳参数
print("最佳参数：", grid_search.best_params_)

# 获取最佳模型
best_ann_model = grid_search.best_estimator_

# 拟合模型
best_ann_model.fit(X_train, y_train)

# 预测测试集数据
y_pred_test = best_ann_model.predict(X_test)
# 预测训练集数据
y_pred_train = best_ann_model.predict(X_train)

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
cv_mse = -cross_val_score(best_ann_model, X, y, cv=kfold, scoring='neg_mean_squared_error')
cv_rmse = np.sqrt(cv_mse)
cv_r2 = cross_val_score(best_ann_model, X, y, cv=kfold, scoring='r2')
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
plt.savefig(r"D:\pytharm\person\picture\K-fold-ANN.png", dpi=600)
plt.show()






# # 10折交叉验证
# cv_results = cross_validate(best_ann_model, X_train, y_train, cv=10, scoring=['neg_mean_squared_error', 'r2'])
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
#
# # 执行10折交叉验证并存储结果
# cv_results = cross_validate(best_ann_model, X_train, y_train,
#                           cv=10,
#                           scoring=['neg_mean_squared_error', 'r2'],
#                           return_train_score=False)
#
# # 计算RMSE和R2分数
# cv_rmse_scores = np.sqrt(-cv_results['test_neg_mean_squared_error'])
# cv_r2_scores = cv_results['test_r2']
#
# # 创建新的图形
# plt.figure(figsize=(16, 7))
#
# # 设置可视化样式
# plt.style.use('seaborn')
# plt.rcParams.update({
#     'font.size': 12,
#     'axes.titlesize': 14,
#     'axes.labelsize': 12,
#     'font.sans-serif': ['SimHei'],
#     'axes.unicode_minus': False
# })
#
# # RMSE可视化
# plt.subplot(1, 2, 1)
# bars = plt.bar(np.arange(1, 11), cv_rmse_scores, color='skyblue', alpha=0.7)
# plt.axhline(y=np.mean(cv_rmse_scores), color='red', linestyle='--',
#            label=f'平均RMSE: {np.mean(cv_rmse_scores):.4f}')
# plt.title('10折交叉验证RMSE分数分布')
# plt.xlabel('折数')
# plt.ylabel('RMSE值')
# plt.legend(loc='upper right')
#
# # 添加RMSE数值标签
# for bar in bars:
#     height = bar.get_height()
#     plt.text(bar.get_x() + bar.get_width()/2,
#             height,
#             f'{height:.4f}',
#             ha='center', va='bottom')
#
# # R²可视化
# plt.subplot(1, 2, 2)
# bars = plt.bar(np.arange(1, 11), cv_r2_scores, color='lightgreen', alpha=0.7)
# plt.axhline(y=np.mean(cv_r2_scores), color='orange', linestyle='--',
#            label=f'平均R²: {np.mean(cv_r2_scores):.4f}')
# plt.title('10折交叉验证R²分数分布')
# plt.xlabel('折数')
# plt.ylabel('R²值')
# plt.legend(loc='lower right')
#
# # 添加R²数值标签
# for bar in bars:
#     height = bar.get_height()
#     plt.text(bar.get_x() + bar.get_width()/2,
#             height,
#             f'{height:.4f}',
#             ha='center', va='bottom')
#
# # 添加总标题和调整布局
# plt.suptitle('人工神经网络模型交叉验证性能评估', fontsize=16, y=1.02)
# plt.tight_layout()
#
# # 保存图形
# plt.savefig('ann_cross_validation_results.png',
#             dpi=300,
#             bbox_inches='tight',
#             pad_inches=0.2)
# plt.show()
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



