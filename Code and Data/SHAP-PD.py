# ========== 忽略所有警告 ==========
import warnings
warnings.filterwarnings('ignore')

# ========== 导入必要库 ==========
import pandas as pd
import numpy as np
import shap
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

shap.initjs()
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ========== 读取并处理数据 ==========
data = pd.read_csv('7.csv')  # 替换为你的文件路径
for col in data.columns:
    if any('%' in str(val) for val in data[col]):
        data[col] = data[col].str.replace('%', '').astype(float)

# 清理特征名称
feature_names = list(data.columns[:-1])
print(f"清理后的特征名称: {feature_names}")

# ========== 特征与目标变量 ==========
X = data.iloc[:, :-1]
y = data.iloc[:, -1]

# 转换为 DataFrame 以用于 SHAP
X_df = pd.DataFrame(X, columns=feature_names)

# ========== 数据集划分 ==========
X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=43)

# ========== 模型训练 ==========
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

# ========== 模型评估 ==========
y_pred_test = xgb_model.predict(X_test)
mse = mean_squared_error(y_test, y_pred_test)
r2 = r2_score(y_test, y_pred_test)
print("测试集 MSE: %.4f" % mse)
print("测试集 R^2: %.4f" % r2)

y_pred_train = xgb_model.predict(X_train)
train_mse = mean_squared_error(y_train, y_pred_train)
train_r2 = r2_score(y_train, y_pred_train)
print("训练集 MSE: %.8f" % train_mse)
print("训练集 R^2: %.8f" % train_r2)

# ========== SHAP 值计算 ==========
explainer = shap.Explainer(xgb_model, X_train)
shap_values = explainer(X_test)

# ========== SHAP Dependence Plot ==========
# 选择你想分析的特征索引（比如第0列）
feature_idx = 2
plt.figure(figsize=(10, 5))
shap.dependence_plot(
    ind=feature_idx,
    shap_values=shap_values.values,
    features=X_test,
    feature_names=feature_names
)
plt.title(f"SHAP依赖图 - 特征：{feature_names[feature_idx]}")
plt.tight_layout()
# plt.savefig('shap_dependence.png', dpi=300)
plt.show()
