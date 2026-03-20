import pandas as pd

skin_drug_valid = pd.read_csv("data/skin_drug_valid_be.csv")

col = skin_drug_valid.columns[[x.startswith('Kp_') for x in skin_drug_valid.columns]]
skin_drug_valid[col] = skin_drug_valid[col].apply(lambda x : 5.0)
# skin_drug_valid["Permeation"] = skin_drug_valid.apply(lambda x : 0.001254 if x["drug"]==3.0 else (x["Permeation"]), axis=1)
# skin_drug_valid["Biliary_CL"] = skin_drug_valid.apply(lambda x : 0.000001 if x["drug"]==6.0 else (x["Biliary_CL"]), axis=1)
# skin_drug_valid["DT_50"] = skin_drug_valid.apply(lambda x : 12.5 if x["drug"]==7.0 else (x["DT_50"]), axis=1)
# skin_drug_valid["Biliary_CL"] = skin_drug_valid.apply(lambda x : 0.0002 if x["drug"]==7.0 else (x["Biliary_CL"]), axis=1)

skin_drug_valid.to_csv("data/skin_drug_valid_adme_0628.csv",index=None)