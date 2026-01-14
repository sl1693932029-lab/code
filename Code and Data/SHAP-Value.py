import shap
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from xgboost.sklearn import XGBRegressor

# 读取数据集
data = pd.read_csv('6.csv', encoding='gbk')
for col in data.columns:
    if any('%' in str(val) for val in data[col]):
        data[col] = data[col].str.replace('%', '').astype(float)

# 清理特征名称
feature_names = list(data.columns[:-1])
print(f"清理后的特征名称: {feature_names}")

# 提取自变量和因变量
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=43
)

# 训练 XGBRegressor
xgb_model = XGBRegressor(
    objective='reg:squarederror',
    eta=0.2,
    max_depth=7,
    gamma=0,
    subsample=0.6,
    colsample_bytree=0.5,
    eval_metric='rmse'
)
xgb_model.fit(X_train, y_train)

# 在测试集上预测并评估
y_pred_test = xgb_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred_test)
test_r2 = r2_score(y_test, y_pred_test)
print(f"均方误差 (MSE): {mse:.4f}")
print(f"决定系数 (R^2): {test_r2:.4f}")

# 训练集预测并评估
y_pred_train = xgb_model.predict(X_train)
train_mse = mean_squared_error(y_train, y_pred_train)
train_r2 = r2_score(y_train, y_pred_train)
print(f"训练集均方误差 (MSE): {train_mse:.8f}")
print(f"训练集决定系数 (R^2): {train_r2:.8f}")

# 1. 初始化 SHAP TreeExplainer
explainer = shap.TreeExplainer(xgb_model)

# 2. 计算 SHAP 值（以训练集为例）
shap_values = explainer.shap_values(X_train)

# 3. Summary Plot（点图）
shap.summary_plot(
    shap_values,
    X_train,
    feature_names=feature_names,
    plot_type="dot",
    show=True
)

# 4. Feature Importance Bar Plot（平均绝对 SHAP 值条形图）
shap.summary_plot(
    shap_values,
    X_train,
    feature_names=feature_names,
    plot_type="bar",
    show=True
)

# 5. 计算平均绝对 SHAP 值并归一化为百分比
mean_abs_shap = np.abs(shap_values).mean(axis=0)
rel_imp = mean_abs_shap / mean_abs_shap.sum()
rel_imp_pct = rel_imp * 100

# 5. 打印各特征的百分比
print("归一化后各特征重要性（%）：")
for name, pct in zip(feature_names, rel_imp_pct):
    print(f"  {name}: {pct:.2f}%")

# 打印每个特征的平均绝对 SHAP 值
print("\n每个特征的平均绝对 SHAP 值：")
for name, value in zip(feature_names, mean_abs_shap):
    print(f"  {name}: {value:.4f}")
plt.show()



# # 6. 绘制相对重要性 (%) 条形图
# plt.figure(figsize=(8, len(feature_names) * 0.4))
# plt.barh(feature_names, rel_imp_pct)
# plt.xlabel("Relative importance (%)")
# plt.title("Normalized Feature Importance by SHAP")
# plt.tight_layout()



# # 1. 初始化 SHAP TreeExplainer（使用lgb_model）
# explainer = shap.TreeExplainer(xgb_model)
#
# # 2. 计算 SHAP 值（以训练集为例）
# shap_values = explainer.shap_values(X_train)
#
# # 3. Summary Plot（点图）
# shap.summary_plot(
#     shap_values,
#     X_train,
#     feature_names=feature_names,
#     plot_type="dot",
#     show=True
# )
#
# # 4. Feature Importance Bar Plot（平均绝对 SHAP 值条形图）
# shap.summary_plot(
#     shap_values,
#     X_train,
#     feature_names=feature_names,
#     plot_type="bar",
#     show=True
# )
#
# # 5. 计算平均绝对 SHAP 值并归一化为百分比
# mean_abs_shap = np.abs(shap_values).mean(axis=0)
# rel_imp = mean_abs_shap / mean_abs_shap.sum()
# rel_imp_pct = rel_imp * 100
#
# # 5. 打印各特征的百分比
# print("归一化后各特征重要性（%）：")
# for name, pct in zip(feature_names, rel_imp_pct):
#     print(f"  {name}: {pct:.2f}%")
#
# # 6. 绘制相对重要性 (%) 条形图
# plt.figure(figsize=(8, len(feature_names) * 0.4))
# plt.barh(feature_names, rel_imp_pct)
# plt.xlabel("Relative importance (%)")
# plt.title("Normalized Feature Importance by SHAP")
# plt.tight_layout()
# plt.show()