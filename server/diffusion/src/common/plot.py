import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
# from ..config import FEATURES
import os

sns.set()
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

##################################################### run under the corpse_diffusion/population/ ###################################################################
####################################################################################################################################################################


# FEATURES = ['年龄', '体重', '身高', '体表面积', '大脑重量', '肾重量', '肝重量', '体重指数', 
#             '心输出量', '红细胞压积', '白蛋白', 'α-糖蛋白', '血清肌酐', '肾小球滤过率']
# FEATURES = ["性别", "年龄", "心脏重量", "肝脏", "肾脏", "肺", "全脑（大脑+小脑+脑干）", "脾脏", "胰腺", "尸长/cm", "体重"]
# FEATURES = ["gender", "age", "heart", "liver", "kidney", "lung", "brain", "spleen", "pancreas", "length", "weight"]
# FEATURES = ["length", "brain", "heart", "fat_thickness", "liver", "spleen", "kidney", "pancreas", "pulse", "lung", "age", "weight", "gender"]
FEATURES = ["length", "brain", "heart", "fat_thickness", "liver", "spleen", "kidney", "pancreas", "pulse", "lung", "age", "weight", "gender"]
Features = {"性别": "gender", "年龄": "age", "心脏重量" :"heart", "肝脏": "liver", "肾脏" :"kidney", "肺": "lung", "全脑（大脑+小脑+脑干）":"brain", "脾脏" : "spleen", "胰腺" : "pancreas", "尸长/cm" :"length", "体重":"weight"}

real_data = pd.read_csv('data/corpse_hubei.csv')
# real_data = real_data.rename(columns = Features)
real_data_none = pd.read_csv("data/filter_hubei_none.csv")
# real_data_none = real_data_none.rename(columns = Features)
# ddpm_data = pd.read_csv('data/ddpm_generate.csv')
ddpm_mask_data = pd.read_csv('data/adult_mask_hubei_corpse.csv')
# ddpm_mask_data = ddpm_mask_data.rename(columns = Features)

def draw(feature):

    plt.figure(figsize=(8, 8))
    sns.kdeplot(real_data_none[feature].drop(real_data_none[real_data_none[feature] == -1].index).values, shade=True, label='real data', color='g')
    # sns.kdeplot(ddpm_data[feature].values, shade=True, label='ddpm data', color='b')
    sns.kdeplot(ddpm_mask_data[feature].values, shade=True, label='ddpm mask data', color='r')
    # feature = Features[feature]
    plt.title(feature)
    plt.xlabel(feature)
    plt.legend()
    plt.savefig('figure/hubei_corpse/' + feature + '.png')
    plt.cla()


def draw_dist(feature_0, feature_1, save_path):
    fig, ax = plt.subplots(1 , 2,constrained_layout=True, figsize=(18, 6))
    data = real_data_none[~real_data_none[[feature_0, feature_1]].isin([-1])]
    axesSub = sns.kdeplot(x=feature_0, y=feature_1, data=data, label='real data', color='g', fill=True, ax=ax[0])
    # axesSub = sns.kdeplot(x=feature_0, y=feature_1, data=real_data, label='real data', color='g', fill=True, ax=ax[0])
    axesSub.set_title('real data')
    # axesSub = sns.kdeplot(x=feature_0, y=feature_1, data=ddpm_data, label='ddpm data', color='b', fill=True, ax=ax[1])
    # axesSub.set_title('ddpm data')
    axesSub = sns.kdeplot(x=feature_0, y=feature_1, data=ddpm_mask_data, label='ddpm mask data', color='r', fill=True, ax=ax[1])
    axesSub.set_title('ddpm mask data')

    plt.savefig(save_path)
    plt.cla()

for f in FEATURES:
    draw(f)


for f1 in FEATURES:
    for f2 in FEATURES:
        if f1 != f2:
            # english_f1 = Features[f1]
            # english_f2 = Features[f2]
            save_dir = 'figure/hubei_corpse/' + f1
            if not os.path.isdir(save_dir):
                os.makedirs(save_dir)
            draw_dist(f1, f2, os.path.join(save_dir, f2 + '.png'))