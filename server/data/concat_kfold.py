import pandas as pd
# drug_name_lst = ["bdkl"]
# i = 0
# for drug in [36]:
#     drug_name = drug_name_lst[i]
#     single_drug = pd.DataFrame()
#     for k in range(5):
#         single_fold = pd.read_csv(f"data/data_kfold/{drug}/{drug}_valid_data_{k}.csv")
#         single_drug = pd.concat([single_drug,single_fold],axis=0)
#     single_drug.to_csv(f"data/test/{drug_name}_train.csv")
#     i += 1

train_tbst = pd.read_csv("data/TBST_train_dose.csv")
valid_tbst = pd.read_csv("data/TBST_valid_dose.csv")
single_drug = pd.concat([train_tbst,valid_tbst],axis=0)
single_drug.to_csv("data/test/tbst_train.csv")