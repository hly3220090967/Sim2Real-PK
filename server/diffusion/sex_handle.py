import numpy as np
import pandas as pd

filename = 'diffusion/clinical_feature_data/MPA_test-DDPM-fill.csv'


mpa_test = pd.read_csv(filename)

mpa_test["human_sex"] = mpa_test["human_sex"].apply(lambda x: 1 if x>0.5 else 0)

mpa_test.to_csv("diffusion/clinical_feature_data/MPA_test-DDPM-fill_2.csv", index=False) 