import numpy as np
import pandas as pd

for drug in [3]:
    for kfold in range(0,5):
        input = f"data_kfold/{drug}/{drug}_valid_data_{kfold}_simul.csv"
        output = f"data_kfold/{drug}/{drug}_valid_data_{kfold}_simul_1.csv"
        raw_data_path = input
        raw = pd.read_csv(input, index_col=None)
        raw_output = raw[raw["formulation"]==1]
        raw_output = raw_output.sort_values(by=["ID","period","time"],ascending=True)
        raw_output.to_csv(output, index=None)