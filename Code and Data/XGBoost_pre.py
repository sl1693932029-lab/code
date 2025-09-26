import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import MinMaxScaler, normalize
from sklearn.inspection import PartialDependenceDisplay
from xgboost.sklearn import XGBRegressor
import os

# 读取数据集
# data = pd.read_csv('selected_features_3.csv')
data = pd.read_csv('7.csv')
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

# 特征重要性可视化
plt.figure(figsize=(10, 6))
features = [feature for feature, _ in sorted_feature_importances]
importances = [importance for _, importance in sorted_feature_importances]
plt.bar(range(len(importances)), importances, align='center')
plt.xticks(range(len(importances)), features, rotation=45)
plt.xlabel('Features')
plt.ylabel('Normalized Importance')
plt.title('Normalized Feature Importances')
plt.tight_layout()
# plt.savefig('D:/pytharm/person/pecture/XGBoost-feature-important.png', dpi=600)
plt.show()



# #》》》》》》》》》》》》》》》》》》》》》 单一因素PDP
#
# import matplotlib.pyplot as plt  # 导入matplotlib.pyplot用于绘图
# import pandas as pd  # 导入pandas用于数据处理
# from sklearn.inspection import PartialDependenceDisplay  # 导入PartialDependenceDisplay用于绘制部分依赖图
# import os  # 导入os用于文件和目录操作
# import re  # 导入re用于正则表达式处理
#
# # 假设 sorted_feature_importances 是一个包含特征及其重要性的列表
# # 假设 xgb_model 是训练好的XGBoost模型
# # 假设 X_train 是训练数据集
#
# results = []  # 初始化一个空列表用于存储拐点数据
#
# # 定义保存路径
# save_path = "D:\\pytharm\\person\\部分依赖图"
#
# # 确保保存路径存在，如果不存在则创建
# if not os.path.exists(save_path):
#     os.makedirs(save_path)
#
#
# def clean_filename(filename):
#     """清理文件名中的非法字符"""
#     return re.sub(r'[\\/*?:"<>|]', '', filename).strip()
#
#
# for feature, _ in sorted_feature_importances:  # 遍历每个特征
#     fig, ax = plt.subplots(figsize=(8, 6))  # 创建一个新的图形和轴对象，设置图形大小为8x6英寸
#     display_xgb = PartialDependenceDisplay.from_estimator(  # 使用PartialDependenceDisplay从估计器创建部分依赖图
#         xgb_model,  # 传递训练好的XGBoost模型
#         X_train,  # 传递训练数据集
#         features=[feature],  # 指定当前特征
#         kind='average',  # 设置类型为平均值
#         grid_resolution=20,  # 设置网格分辨率
#         ax=ax  # 传递轴对象
#     )
#
#     # 获取拐点数据
#     lines = display_xgb.axes_.ravel()[0].lines  # 获取线条对象
#     for line in lines:  # 遍历每条线
#         x_data = line.get_xdata()  # 获取x坐标数据
#         y_data = line.get_ydata()  # 获取y坐标数据
#
#         # 将数据存储在DataFrame中
#         df = pd.DataFrame({  # 创建一个新的DataFrame
#             'Feature': feature,  # 添加特征列
#             'x': x_data,  # 添加x坐标列
#             'y': y_data  # 添加y坐标列
#         })
#         results.append(df)  # 将DataFrame添加到结果列表中
#
#     ax.set_ylim([0.25, 1.25])  # 设置y轴范围为0.25到1.25
#     ax.set_ylabel('Predicted degradation rate', labelpad=10, fontsize=16)  # 设置y轴标签
#     ax.set_xlabel(feature, fontsize=16)  # 设置x轴标签为当前特征名
#     ax.tick_params(axis='both', which='major', labelsize=14)  # 设置主刻度标签字体大小为14
#     for line in lines:  # 遍历每条线
#         line.set_linewidth(3)  # 设置线条宽度为3
#
#     # 清理特征名称以适合作为文件名
#     cleaned_feature = clean_filename(feature)
#
#     # 保存图像，设置dpi=600
#     filename = os.path.join(save_path, f"{cleaned_feature}_partial_dependence.png")  # 构建文件名并指定保存路径
#     plt.savefig(filename, dpi=600)  # 保存图像，设置分辨率为600dpi
#     plt.close(fig)  # 关闭图形以释放内存
#
# # 将所有结果合并到一个DataFrame中
# all_results = pd.concat(results, ignore_index=True)  # 合并所有结果为一个DataFrame
#
# # 保存到Excel文件
# excel_filename = os.path.join(save_path, "partial_dependence_results.xlsx")  # 构建Excel文件名并指定保存路径
# all_results.to_excel(excel_filename, index=False)  # 将结果保存到Excel文件中，不包含索引

# 》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》》"""
"""
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
# 绘制单因素部分依赖图，每个特征放在单独窗口显示
for feature, _ in sorted_feature_importances:
    fig, ax = plt.subplots(figsize=(8, 6))
    display_xgb = PartialDependenceDisplay.from_estimator(
        xgb_model,
        X_train,
        features=[feature],
        kind='average',
        grid_resolution=20,
        ax=ax
    )
    ax.set_ylim([0.25, 1.25])
    ax.set_ylabel('Predicted degradation rate', labelpad=10, fontsize=16)
    ax.set_xlabel(feature, fontsize=16)
    ax.tick_params(axis='both', which='major', labelsize=14)
    for line in display_xgb.axes_.ravel()[0].lines:
        line.set_linewidth(3)
    plt.show()
# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
"""





# >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>画回归图像>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>
# 计算拟合直线的斜率和截距（测试集）
test_slope, test_intercept = np.polyfit(y_test, y_pred_test, 1)
# 计算拟合直线的斜率和截距（训练集）
train_slope, train_intercept = np.polyfit(y_train, y_pred_train, 1)

# 计算置信区间和预测区间
def get_confidence_prediction_bands(y_true, y_pred, confidence=0.95):
    n = len(y_true)
    se = np.sqrt(np.sum((y_true - y_pred) ** 2) / (n - 2))
    t_value = 1.96  # for 95% confidence interval

    pred_band = t_value * se * np.sqrt(1 + 1 / n)
    conf_band = t_value * se * np.sqrt(1 / n)

    return conf_band, pred_band

test_conf_band, test_pred_band = get_confidence_prediction_bands(y_test, y_pred_test)
train_conf_band, train_pred_band = get_confidence_prediction_bands(y_train, y_pred_train)

# 绘制测试集的拟合图像
plt.figure(figsize=(8, 6))
ax = plt.gca()
ax.spines['bottom'].set_linewidth(1)
ax.spines['left'].set_linewidth(1)
ax.spines['right'].set_linewidth(1)
ax.spines['top'].set_linewidth(1)

# 设置横坐标的长度（范围）
plt.xlim(y_test.min() - 0.2, y_test.max())

plt.plot([y_test.min(), y_test.max()],
         [test_slope * y_test.min() + test_intercept, test_slope * y_test.max() + test_intercept],
         color='black',
         linestyle='dashdot',
         linewidth=1.5,
         alpha=0.6,
         label='Linear Fit')

plt.scatter(y_pred_test, y_test, color='#00FFFF', marker='o', alpha=0.9, label='Testing dataset', edgecolor='black', s=70,
            linewidth=0.5)

# 绘制95%置信区间
plt.fill_between([y_test.min(), y_test.max()],
                 [test_slope * y_test.min() + test_intercept - test_conf_band,
                  test_slope * y_test.max() + test_intercept - test_conf_band],
                 [test_slope * y_test.min() + test_intercept + test_conf_band,
                  test_slope * y_test.max() + test_intercept + test_conf_band],
                 color='#FFA500',
                 alpha=0.5,
                 label='95% Confidence Band')

# 绘制95%预测区间
plt.fill_between([y_test.min(), y_test.max()],
                 [test_slope * y_test.min() + test_intercept - test_pred_band,
                  test_slope * y_test.max() + test_intercept - test_pred_band],
                 [test_slope * y_test.min() + test_intercept + test_pred_band,
                  test_slope * y_test.max() + test_intercept + test_pred_band],
                 color='#90EE90',
                 alpha=0.3,
                 label='95% Prediction Band')

# plt.xlabel(r'Predicted $q_e$ (mg/g)', fontsize=20, fontweight='bold', color='black', fontname='Arial')
plt.xlabel('Predicted degradation rate', fontsize=32, fontweight='normal', color='black', fontname='Arial')  # 设置横纵坐标标签
plt.ylabel('Actual degradation rate', fontsize=32, fontweight='normal', color='black', fontname='Arial')
plt.xticks(fontsize=30, fontweight='normal', fontname='Arial', color='black')  # 设置横纵坐标数值标签     bold
plt.yticks(fontsize=30, fontweight='normal', fontname='Arial', color='black')
# 设置坐标轴短线的开口方向为向内
plt.tick_params(axis='both', direction='in', length=3)

# 调整图例的位置和字体
plt.legend(loc='upper left', frameon=False, prop={'weight': 'normal', 'size': 21, 'family': 'Arial'})

# 添加文本
plt.text(0.60, 0.02, f'Fitting equation:\ny = {test_slope:.2f}x + {test_intercept:.2f}\nR$^2$: {test_r2:.2f}',
         fontsize=25, color='black', ha='left', va='bottom', fontname='Arial', fontweight='normal',
         transform=ax.transAxes)

# 去掉网格
plt.grid(False)

plt.tight_layout()

# # 判断并创建保存图像的文件夹（如果不存在）
# if not os.path.exists('D:/pytharm/person/pecture/'):
#     os.makedirs('D:/pytharm/person/pecture/')

# 保存测试集拟合图像
plt.savefig('D:/pytharm/person/regression forecasting/8组特征量/XGBoost-test_fit.png', dpi=600)
# plt.savefig('C:/class/result/model-pre-result/123/CNN-test_fit.png', dpi=600)
plt.show()

# 绘制训练集的拟合图像
plt.figure(figsize=(8, 6))
ax = plt.gca()
ax.spines['bottom'].set_linewidth(1)
ax.spines['left'].set_linewidth(1)
ax.spines['right'].set_linewidth(1)
ax.spines['top'].set_linewidth(1)

# 设置横坐标的长度（范围）
plt.xlim(y_train.min() - 0.2, y_train.max())

plt.plot([y_train.min(), y_train.max()],
         [train_slope * y_train.min() + train_intercept, train_slope * y_train.max() + train_intercept],
         color='black',
         linestyle='dashdot',
         linewidth=1.5,
         alpha=0.6,
         label='Linear Fit')

plt.scatter(y_pred_train, y_train, color='#00BFFF', marker='o', alpha=0.9, label='Training dataset', edgecolor='black',
            s=70, linewidth=0.5)

# 绘制95%置信区间
plt.fill_between([y_train.min(), y_train.max()],
                 [train_slope * y_train.min() + train_intercept - train_conf_band,
                  train_slope * y_train.max() + train_intercept - train_conf_band],
                 [train_slope * y_train.min() + train_intercept + train_conf_band,
                  train_slope * y_train.max() + train_intercept + train_conf_band],
                 color='#F08080',
                 alpha=0.5,
                 label='95% Confidence Band')

# 绘制95%预测区间
plt.fill_between([y_train.min(), y_train.max()],
                 [train_slope * y_train.min() + train_intercept - train_pred_band,
                  train_slope * y_train.max() + train_intercept - train_pred_band],
                 [train_slope * y_train.min() + train_intercept + train_pred_band,
                  train_slope * y_train.max() + train_intercept + train_pred_band],
                 color='#FFDAB9',
                 alpha=0.3,
                 label='95% Prediction Band')

plt.xlabel('Predicted degradation rate', fontsize=32, fontweight='normal', color='black', fontname='Arial')  # 设置横纵坐标标签
plt.ylabel('Actual degradation rate', fontsize=32, fontweight='normal', color='black', fontname='Arial')
# plt.title('Test Data: True vs. Predicted values', fontsize=22, fontweight='bold', color='black', fontname='Arial')
plt.xticks(fontsize=30, fontweight='normal', fontname='Arial', color='black')  # 设置横纵坐标数值标签     bold
plt.yticks(fontsize=30, fontweight='normal', fontname='Arial', color='black')
# 设置坐标轴短线的开口方向为向内
plt.tick_params(axis='both', direction='in', length=3)

# 调整图例的位置和字体
plt.legend(loc='upper left', frameon=False, prop={'weight': 'normal', 'size': 22, 'family': 'Arial'})

# 添加文本
plt.text(0.6, 0.02, f'Fitting equation:\ny = {train_slope:.2f}x + {train_intercept:.2f}\nR$^2$: {train_r2:.4f}',
         fontsize=25, color='black', ha='left', va='bottom', fontname='Arial', fontweight='normal', transform=ax.transAxes)

plt.grid(False)
plt.tight_layout()

# 保存训练集拟合图像
plt.savefig('D:/pytharm/person/regression forecasting/8组特征量/XGBoost-train_fit.png', dpi=600)
# plt.savefig('C:/class/result/model-pre-result/123/CNN-train_fit.png', dpi=600)
plt.show()


