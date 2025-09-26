import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, normalize
from sklearn.inspection import PartialDependenceDisplay
from xgboost.sklearn import XGBRegressor
import os
import re

# 读取数据集
# data = pd.read_csv('selected_features_3.csv')
data = pd.read_csv('测试.csv')
for col in data.columns:
    if any('%' in str(val) for val in data[col]):
        data[col] = data[col].str.replace('%', '').astype(float)
# data = pd.read_csv('666.csv')

# 清理特征名称，去除空格和特殊字符
feature_names = list(data.columns[:-1])  # 获取清理后的特征名称
print(f"清理后的特征名称: {feature_names}")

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

#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>feature important>>>>>>>>>>>>>>>>>>>>>>>>>

# 使用XGBoost计算特征重要性（基于增益方式获取原始重要性）
feature_importances = xgb_model.get_booster().get_score(importance_type='gain')
original_importances = np.array([v for _, v in feature_importances.items()])

# 进行归一化处理，使特征重要性总和为1
normalized_importances = original_importances / np.sum(original_importances)

# 将归一化后的特征重要性与特征名称组合，并按照重要性从大到小排序
sorted_feature_importances = sorted(
    [(feature, importance) for feature, importance in zip(feature_importances.keys(), normalized_importances)],
    key=lambda x: x[1],
    reverse=True
)

print("Normalized Feature importances:")
for feature, importance in sorted_feature_importances:
    print(f"Feature {feature}: Importance {importance}")

#>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>> Partial Dependence Plot >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>

# 假设 sorted_feature_importances 是一个包含特征及其重要性的列表
# 假设 xgb_model 是训练好的XGBoost模型
# 假设 X_train 是训练数据集

results = []  # 初始化一个空列表用于存储拐点数据

# 定义保存路径 (注意：在实际运行环境中，可能需要调整此路径或确保有写入权限)
# save_path = "D:\\pytharm\\person\\部分依赖图\\4PDP"
# 如果在不支持的环境或没有权限，可以注释掉保存图片的部分，或者使用当前目录
save_path = "./pdp_plots"
if not os.path.exists(save_path):
    os.makedirs(save_path)

def clean_filename(filename):
    """清理文件名中的非法字符"""
    return re.sub(r'[\\/*?:"<>|]', '', filename).strip()

# 为了演示，我们只绘制前5个最重要的特征的部分依赖图
num_top_features_to_plot = 8
top_features = [feature for feature, _ in sorted_feature_importances[:num_top_features_to_plot]]

for feature in top_features:  # 遍历最重要的特征
    fig, ax = plt.subplots(figsize=(8, 6))  # 创建一个新的图形和轴对象，设置图形大小为8x6英寸
    display_xgb = PartialDependenceDisplay.from_estimator(  # 使用PartialDependenceDisplay从估计器创建部分依赖图
        xgb_model,  # 传递训练好的XGBoost模型
        X_train,  # 传递训练数据集
        features=[feature],  # 指定当前特征
        kind='average',  # 设置类型为平均值
        grid_resolution=20,  # 设置网格分辨率
        ax=ax  # 传递轴对象
    )

    # 获取拐点数据
    lines = display_xgb.axes_.ravel()[0].lines  # 获取线条对象
    for line in lines:  # 遍历每条线
        x_data = line.get_xdata()  # 获取x坐标数据
        y_data = line.get_ydata()  # 获取y坐标数据

        # 将数据存储在DataFrame中
        df = pd.DataFrame({  # 创建一个新的DataFrame
            'Feature': feature,  # 添加特征列
            'x': x_data,  # 添加x坐标列
            'y': y_data  # 添加y坐标列
        })
        results.append(df)  # 将DataFrame添加到结果列表中

    ax.set_ylim([0.25, 1.25])  # 设置y轴范围为0.25到1.25
    ax.set_ylabel('Predicted degradation rate', labelpad=10, fontsize=16)  # 设置y轴标签
    ax.set_xlabel(feature, fontsize=16)  # 设置x轴标签为当前特征名
    ax.tick_params(axis='both', which='major', labelsize=14)  # 设置主刻度标签字体大小为14
    for line in lines:  # 遍历每条线
        line.set_linewidth(3)  # 设置线条宽度为3

    # 清理特征名称以适合作为文件名
    cleaned_feature = clean_filename(feature)

    # 显示图像
    plt.title(f'Partial Dependence Plot for {feature}')
    plt.tight_layout()
    plt.show()
    # 如果需要保存图片，请取消下面两行的注释
    # filename = os.path.join(save_path, f"{cleaned_feature}_partial_dependence.png")  # 构建文件名并指定保存路径
    # plt.savefig(filename, dpi=600)  # 保存图像，设置分辨率为600dpi
    plt.close(fig)  # 关闭图形以释放内存

# 将所有结果合并到一个DataFrame中
if results: # 检查results是否为空，避免报错
    all_results = pd.concat(results, ignore_index=True)  # 合并所有结果为一个DataFrame
    print("\nSample of Partial Dependence Data:")
    print(all_results.head())

    # 保存到Excel文件 (如果需要保存，请取消下面三行的注释)
    # excel_filename = os.path.join(save_path, "partial_dependence_results.xlsx")  # 构建Excel文件名并指定保存路径
    # all_results.to_excel(excel_filename, index=False)  # 将结果保存到Excel文件中，不包含索引
    # print(f"\nPartial dependence data saved to {excel_filename}")







