import pandas as pd
import numpy as np
import random

final_output = pd.read_csv('data/simulated_data/generate_ske_data.csv')
unique_ids = final_output['ID'].unique()
train_ids = random.sample(list(unique_ids), k=int(len(unique_ids) * 0.05))
train_data = final_output[final_output['ID'].isin(train_ids)].reset_index(drop=True)
valid_ids = random.sample(list(unique_ids), k=int(len(unique_ids) * 0.01))
valid_data = final_output[final_output['ID'].isin(valid_ids)].reset_index(drop=True)
train_data.to_csv('data/simulated_data/generate_ske_train_test.csv', index=False)
valid_data.to_csv('data/simulated_data/generate_ske_valid_test.csv', index=False)
