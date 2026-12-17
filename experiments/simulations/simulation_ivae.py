"""
Run a minimal iVAE (Khemakhem et al. 2020, "Variational autoencoders and
nonlinear ICA: A unifying framework") on the same simulation as
`simulation.py`, and produce a combined plot.

iVAE conditions the prior on latent z on the auxiliary observed variable Y:
  - encoder q(z | x, Y) = N(mu_phi(x, Y), Sigma_phi(x, Y))
  - decoder p(x | z) = N(f_theta(z), sigma_x^2 I)
  - conditional prior p(z | Y) = N(mu_lambda(Y), Sigma_lambda(Y))

The ELBO is
  E_q[log p(x|z)] + E_q[log p(z|Y) - log q(z|x,Y)].

We use small MLPs (2 hidden layers, ReLU) and Gaussian (factorized)
distributions throughout, matching the original iVAE_simple variant.

Requirements:
    pip install torch

Usage:
    python simulation.py        # produces sim_results.npz
    python simulation_ivae.py   # produces ivae_results.npz + plots
"""
# import os
# os.environ["OMP_NUM_THREADS"] = "1"
# os.environ["OPENBLAS_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"
# os.environ["BLIS_NUM_THREADS"] = "1"
# os.environ["NUMEXPR_NUM_THREADS"] = "1"
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["BLIS_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

# methods:
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


# import sys
# import numpy as np
# import numpy.core
# sys.modules.setdefault('numpy._core', numpy.core)
# sys.modules.setdefault('numpy._core.multiarray', numpy.core.multiarray)
# sys.modules.setdefault('numpy._core.numeric', numpy.core.numeric)
# sys.modules.setdefault('numpy._core.umath', numpy.core.umath)

# import warnings
# import time
# from sklearn.preprocessing import scale
# from scipy.optimize import linear_sum_assignment
# from concurrent.futures import ProcessPoolExecutor

import sys
import warnings
import numpy as np
from sklearn.preprocessing import scale
from scipy.optimize import linear_sum_assignment
import time
from concurrent.futures import ProcessPoolExecutor
warnings.filterwarnings("ignore")

# imports
from simulation_utils import *
from data_generation import *


artificial = True
real = False

file_name = 'output'
os.makedirs(file_name, exist_ok=True)

if artificial:
    n_epochs = 2000
    N_experiments = 20
    max_workers = 5

    scenario = sys.argv[1]
    Sigma_Y = sys.argv[2]
    beta_type = sys.argv[3]

    if scenario == 'vary_alpha':
        param_list = vary_alpha(name=Sigma_Y, beta_type=beta_type)
    if scenario == 'vary_N':
        param_list = vary_N(name=Sigma_Y, beta_type=beta_type)
    if scenario == "vary_noise":
        param_list = vary_noise(name=Sigma_Y, beta_type=beta_type)
    if scenario == 'vary_beta':
        param_list = vary_beta(name=Sigma_Y, beta_type=beta_type)

    param_list_all = []
    for i in range(len(param_list)):
        param_list_all_tmp = {
            'param': param_list[i],
            'param_ind': i,
            'Sigma_Y': Sigma_Y,
            'beta_type': beta_type
        }
        param_list_all.append(param_list_all_tmp)
if real:
    n_epochs = 5000
    X_name = 'su_clip'
    Y_name = 'su_y'
    nfolds = 5
    K = 20
    N_experiments = 1
    max_workers = 5
    param_list_all = []
    for i in range(nfolds):
        param_list_all_tmp = {
            'param_ind': i,
            'X_name': X_name,
            'Y_name': Y_name,
            'K': K
        }
        param_list_all.append(param_list_all_tmp)


# ------------------- iVAE model -------------------

class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden=64, n_layers=2):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(n_layers):
            layers += [nn.Linear(d, hidden), nn.LeakyReLU(0.1)]
            d = hidden
        layers += [nn.Linear(d, out_dim)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class iVAE(nn.Module):
    """
    iVAE with Gaussian factorized prior/posterior/likelihood,
    matching the simple variant from Khemakhem et al. (2020).

    - encoder: q(z | x, y) = N(mu_enc(x, y), diag(exp(logvar_enc(x, y))))
    - prior:   p(z | y)    = N(mu_pri(y), diag(exp(logvar_pri(y))))
    - decoder: p(x | z)    = N(f(z), sigma_x^2 I), sigma_x learned
    """

    def __init__(self, D, K, P, hidden=64, n_layers=2):
        super().__init__()
        self.K = K
        self.encoder = MLP(D + P, 2 * K, hidden, n_layers)         # outputs mu, logvar
        self.prior   = MLP(P,     2 * K, hidden, n_layers)
        self.decoder = MLP(K,     D,     hidden, n_layers)
        # learned isotropic decoder noise
        self.log_sigma_x = nn.Parameter(torch.zeros(1))

    def encode(self, x, y):
        h = self.encoder(torch.cat([x, y], dim=1))
        mu, logvar = h.chunk(2, dim=1)
        return mu, logvar

    def prior_params(self, y):
        h = self.prior(y)
        mu, logvar = h.chunk(2, dim=1)
        return mu, logvar

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def forward(self, x, y):
        mu_q, logvar_q = self.encode(x, y)
        z = self.reparam(mu_q, logvar_q)
        x_hat = self.decoder(z)
        mu_p, logvar_p = self.prior_params(y)
        return x_hat, mu_q, logvar_q, mu_p, logvar_p, z

    def elbo(self, x, y, beta_kl=1.0):
        x_hat, mu_q, logvar_q, mu_p, logvar_p, _ = self.forward(x, y)

        # log p(x|z) under N(x_hat, sigma_x^2 I)
        sigma2 = torch.exp(2 * self.log_sigma_x)
        log_lik = -0.5 * ((x - x_hat) ** 2 / sigma2 + 2 * self.log_sigma_x
                          + np.log(2 * np.pi))
        log_lik = log_lik.sum(dim=1)

        # KL(q(z|x,y) || p(z|y)) for diagonal Gaussians
        kl = 0.5 * (logvar_p - logvar_q
                    + (torch.exp(logvar_q) + (mu_q - mu_p) ** 2)
                      / torch.exp(logvar_p) - 1)
        kl = kl.sum(dim=1)

        return -(log_lik - beta_kl * kl).mean()


def fit_ivae(X_concat, Y, K, P, seed, n_epochs=500, lr=1e-3, batch=256,
             hidden=64, n_layers=2, verbose=False):
    """
    Fit iVAE and return Z = posterior mean for each x (using x, y as input).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cpu"
    D = X_concat.shape[1]
    X_t = torch.tensor(X_concat, dtype=torch.float32, device=device)
    Y_t = torch.tensor(Y,        dtype=torch.float32, device=device)

    model = iVAE(D=D, K=K, P=P, hidden=hidden, n_layers=n_layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ds = TensorDataset(X_t, Y_t)
    dl = DataLoader(ds, batch_size=batch, shuffle=True)

    for epoch in range(n_epochs):
        for xb, yb in dl:
            opt.zero_grad()
            loss = model.elbo(xb, yb)
            loss.backward()
            opt.step()
        if verbose and (epoch % 100 == 0 or epoch == n_epochs - 1):
            print(f"  iVAE epoch {epoch}: loss={loss.item():.3f}")

    model.eval()
    with torch.no_grad():
        mu_q, _ = model.encode(X_t, Y_t)
    return mu_q.cpu().numpy()


# ------------------- one run -------------------

def one_run(seed, params):
    if artificial:
        param = params['param']

        x, y, z, w, data = generate_data(**param, seed=seed)
        x_concat = np.hstack(x)
        K = z.shape[1]
        P = y.shape[1]
        betas = params['param']['beta']
        sigma_y = params['param']['Sigma_Y']

    if real:
        X_name = params['X_name']
        Y_name = params['Y_name']
        fold = params['param_ind']
        K = params['K']

        # sys.modules['numpy._core'] = np.core
        X = np.load("input/"+X_name+".npz", allow_pickle=True)['X'].item()
        Y = np.load("input/"+Y_name+".npz", allow_pickle=True)['X']
        # with open("input/"+X_name+'.dill', "rb") as f:
        #     X = dill.load(f)
        # with open("input/"+Y_name+'.dill', "rb") as f:
        #     Y = dill.load(f)
        P = Y.shape[1]
        X_cv, Y_cv = cross_val_dataset(X, Y, fold)

        data = X_cv
        y = Y_cv
        x = [X_cv['M'+str(i)] for i in range(len(X_cv))]
        x_concat = np.hstack(x)

    out = {}
    # iVAE outputs are not paired to Y by construction, but the conditional
    # prior should pull the first P-or-so dimensions toward Y if iVAE works.
    # Use Hungarian as for other unsupervised-style readouts.
    t0 = time.perf_counter()
    Z = fit_ivae(x_concat, y, K=K, P=P, seed=seed, n_epochs=n_epochs)
    cols, signs = hungarian_match(Z, y)
    t1 = time.perf_counter() - t0  
    out["iVAE"] = evaluate(Z[:, cols] * signs, y, x_concat, Z_full=Z, compute_dci=True) + (t1,)
    return out

# ------------------------- driver -------------------------

def one_param_set(params, save_path=file_name):
    n_reps = N_experiments
    seeds = list(range(n_reps))
    all_results = []
    for s in seeds:
        print(f"--- repetition {s+1}/{n_reps} (seed={s}) ---")
        r = one_run(seed=s, params=params)
        all_results.append(r)
        # for k, v in r.items():
        #     print(f"  {k:18s}  corr={v[0]:.3f}  frob={v[1]:.3f}")

        # aggregate
        methods = list(all_results[0].keys())
        agg = {}
        for m in methods:
            arr = np.empty(n_reps, dtype=object)
            for i, r in enumerate(all_results):
                arr[i] = r[m]
            agg[m] = arr
        param_ind = params['param_ind']
        if artificial:
            Sigma_Y = params['Sigma_Y']
            beta_type = params['beta_type']
            save_path_ = os.path.join(save_path, Sigma_Y+"_"+beta_type+"_"+scenario+'_'+str(param_ind)+"_ivae.npz")
            np.savez(save_path_, **{m: agg[m] for m in methods})
        if real:
            X_name = params['X_name']
            Y_name = params['Y_name']
            K = params['K']
            save_path_ = os.path.join(save_path, X_name+"_"+Y_name+'_'+str(K)+"_"+str(param_ind)+"_ivae.npz")
            np.savez(save_path_, **{m: agg[m] for m in methods})
    print('saved at: '+save_path)
    return agg

if __name__ == '__main__':
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        executor.map(one_param_set, param_list_all)
    # one_param_set(param_list_all[4])
