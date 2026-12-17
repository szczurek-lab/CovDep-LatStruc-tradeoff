"""
Prepare the breast TCGA input for the run scripts (from read_ds.ipynb, section "Breast TCGA").

Reads  data/BreastTCGA/{mirna,mrna,protein,subtype}.csv  (see get_breastTCGA.R)
Writes input/breastTCGA.npz     views {'M0': miRNA, 'M1': mRNA, 'M2': protein}, each standardized
       input/breastTCGA_y.npz   one-hot subtype indicators (Basal, Her2, LumA)
       input/breastTCGA_ys.npz  the same, standardized

Usage (from experiments/real_data):
    python prepare_breastTCGA.py
"""
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import scale

DATA = os.path.join("data", "BreastTCGA")
os.makedirs("input", exist_ok=True)

# covariates
response = pd.read_table(os.path.join(DATA, "subtype.csv"), sep=",", index_col=0)
Y = pd.get_dummies(response["x"], columns=["x"])
Y_names = np.array(Y.columns)
Y = np.array(Y)
print("covariates:", Y_names, Y.shape)

# views
m0 = pd.read_table(os.path.join(DATA, "mirna.csv"), sep=",", header=0, index_col=0)
m1 = pd.read_table(os.path.join(DATA, "mrna.csv"), sep=",", header=0, index_col=0)
m2 = pd.read_table(os.path.join(DATA, "protein.csv"), sep=",", header=0, index_col=0)
print("views:", m0.shape, m1.shape, m2.shape)

factm_input = {
    "M0": scale(m0),
    "M1": scale(m1),
    "M2": scale(m2),
}

np.savez("input/breastTCGA.npz", X=factm_input)
np.savez("input/breastTCGA_y.npz", X=Y)
np.savez("input/breastTCGA_ys.npz", X=scale(Y))
print("saved to input/")
