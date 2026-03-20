import numpy as np
import pandas as pd

mmf_train = pd.read_csv("data/train_1020/train_1020_result_train.csv")
mmf_valid = pd.read_csv("data/train_1020/train_1020_result_valid.csv").drop["dose_time"]
mmf_event = pd.read_csv("data/train_MMF.csv")[["population","compound","adme","time","dose","meal_time","ven_p","dose_time"]]

mmf_valid_event = pd.merge(mmf_valid,mmf_event,how = "inner",on = ["population","compound","adme","time","dose","ven_p","meal_time"])