import pandas as pd


train = pd.read_csv('data/skin_drug_train_be.csv')
valid = pd.read_csv('data/skin_drug_valid_be.csv')

# 合并数据集
data = pd.concat([train, valid], ignore_index=True)
drug_ids=[0,1,2,3,4,5,6,7,8,9,34,35]


for drug in drug_ids:
    new_train=data[data['drug']!=drug]
    new_valid=data[data['drug']==drug]
    new_train.to_csv(f"data/data_loo_skin_drug/drug_id={drug}_train.csv",index=False)
    new_valid.to_csv(f"data/data_loo_skin_drug/drug_id={drug}_valid.csv",index=False)
    