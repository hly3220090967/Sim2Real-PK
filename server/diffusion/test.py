import numpy as np
import pandas as pd

cols = ['1','2','3','4']
raw=pd.DataFrame(data=[[1,np.nan,3,np.nan],[np.nan,5,6,11],[7,8,np.nan,10], [np.nan,np.nan,np.nan,np.nan]], columns=cols)
fill=pd.DataFrame(data=[[1,2,3,12],[4,5,6,11],[7,8,9,10], [14,14,12,15]], columns=cols)
print('raw',raw)
print('fill', fill)
mean_fill = np.mean(raw.reshape(-1, 145, len(cols)), axis=1)

# 使用广播将均值数组扩展为与原始数据相同形状的数组
broadcasted_mean_fill = mean_fill[:, np.newaxis, :].repeat(145, axis=1).reshape(-1, len(cols))

# 将大数组的对应位置赋值为均值数组
raw[:, cols_indices] = np.where(np.isnan(raw[:, cols_indices]), broadcasted_mean_fill, raw[:, cols_indices])
print('raw-filled:', raw)