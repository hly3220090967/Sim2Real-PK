import pandas as pd
from common.visual_utils import plot_distributions

if __name__ == '__main__':
    # raw = pd.read_csv('data_fewshot/pkdb_final.csv')
    raw1 = pd.read_csv('data/datasets/pksim_5000.csv', index_col=None)
    raw2 = pd.read_csv('data/datasets/lab_726.csv', index_col=None)
    cols = list(set(raw1.columns.tolist() + raw2.columns.tolist()))
    raw = pd.concat([raw1.reindex(columns=cols), raw2.reindex(columns=cols)])
    gen = pd.read_csv('data_fewshot/pkdb_final-DDPM-fill.csv', index_col=None)
    plot_distributions(raw, gen)