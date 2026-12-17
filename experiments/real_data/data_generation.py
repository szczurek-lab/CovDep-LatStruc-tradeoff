import numpy as np
import scipy as scp
from sklearn.preprocessing import scale


def generate_data(N, D, M, K, beta, Sigma_Y, noise_to_signal_ratio, Y_distribution, seed):

    np.random.seed(seed)

    K_informed = beta.shape[0]

    # sample covariates
    if Y_distribution == 'normal':
        y = np.random.multivariate_normal(mean=np.zeros(K_informed), cov=Sigma_Y, size=N)
        y = scale(y)

    # sample factors
    z = np.random.normal(size=(N, K))
    for k in range(K_informed):
        z[:,k] = np.random.normal(beta[k]*y[:,k], np.sqrt(1-beta[k]**2))
    
    # generate loading matrices and data
    w = []
    x = []
    data_var = noise_to_signal_ratio*K
    data_std = np.sqrt(noise_to_signal_ratio*K)
    for m in range(M):
        w_m = np.random.normal(size=(K, D))*np.random.binomial(n=1, p=0.9, size=(K, D))
        x_m = np.dot(z, w_m) + data_std*np.random.normal(size=(N, D))

        w.append(w_m)
        x.append(x_m)

    model_input = {'M'+str(m): scale(x[m]) for m in range(M)}

    return x, y, z, w, model_input

def generate_Sigma_Y(name, K_informed):
    if K_informed > 5:
        raise ValueError("Generation of Sigma_Y is permitted only for K_informed <= 5.")
    if name == 'AR':
        rho = 0.4
        idx = np.arange(K_informed)
        Sigma_Y = rho ** np.abs(np.subtract.outer(idx, idx))
        Sigma_Y = Sigma_Y[:,[0,2,4,1,3]][[0,2,4,1,3], :]
    if name == 'pos_neg_1':
        Sigma_Y = np.array([
            [ 1.0,  0.5, -0.4, -0.2,  0.2, -0.2,  0.4,  0.0,  0.2, -0.3],
            [ 0.5,  1.0, -0.4,  0.3,  0.2,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.4, -0.4,  1.0,  0.2, -0.2,  0.0, -0.2, -0.2, -0.2, -0.1],
            [-0.2,  0.3,  0.2,  1.0,  0.5,  0.2, -0.3,  0.1,  0.0,  0.0],
            [ 0.2,  0.2, -0.2,  0.5,  1.0,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.2,  0.2,  0.0,  0.2,  0.2,  1.0, -0.1,  0.1,  0.2, -0.3],
            [ 0.4, -0.3, -0.2, -0.3, -0.3, -0.1,  1.0,  0.2,  0.0, -0.1],
            [ 0.0,  0.2, -0.2,  0.1,  0.2,  0.1,  0.2,  1.0,  0.4,  0.2],
            [ 0.2,  0.2, -0.2,  0.0,  0.2,  0.2,  0.0,  0.4,  1.0, -0.1],
            [-0.3, -0.1, -0.1,  0.0, -0.1, -0.3, -0.1,  0.2, -0.1, 1.0]])
    if name == 'pos_neg_2':
        Sigma_Y = np.array([
            [ 1.0,  0.4, -0.3, -0.2,  0.1, -0.2,  0.4,  0.0,  0.2, -0.3],
            [ 0.4,  1.0, -0.2,  0.3,  0.1,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.3, -0.2,  1.0,  0.2, -0.2,  0.0, -0.2, -0.2, -0.2, -0.1],
            [-0.2,  0.3,  0.2,  1.0,  0.2,  0.2, -0.3,  0.1,  0.0,  0.0],
            [ 0.1,  0.1, -0.2,  0.2,  1.0,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.2,  0.2,  0.0,  0.2,  0.2,  1.0, -0.1,  0.1,  0.2, -0.3],
            [ 0.4, -0.3, -0.2, -0.3, -0.3, -0.1,  1.0,  0.2,  0.0, -0.1],
            [ 0.0,  0.2, -0.2,  0.1,  0.2,  0.1,  0.2,  1.0,  0.4,  0.2],
            [ 0.2,  0.2, -0.2,  0.0,  0.2,  0.2,  0.0,  0.4,  1.0, -0.1],
            [-0.3, -0.1, -0.1,  0.0, -0.1, -0.3, -0.1,  0.2, -0.1, 1.0]])
    if name == 'pos_neg_3':
        Sigma_Y = np.array([
            [ 1.0,  0.4, -0.3, -0.2,  0.1, -0.2,  0.4,  0.0,  0.2, -0.3],
            [ 0.4,  1.0, -0.2,  0.3,  0.1,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.3, -0.2,  1.0,  0.2, -0.2,  0.0, -0.2, -0.2, -0.2, -0.1],
            [-0.2,  0.3,  0.2,  1.0,  0.2,  0.2, -0.3,  0.1,  0.0,  0.0],
            [ 0.1,  0.1, -0.2,  0.2,  1.0,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.2,  0.2,  0.0,  0.2,  0.2,  1.0, -0.1,  0.1,  0.2, -0.3],
            [ 0.4, -0.3, -0.2, -0.3, -0.3, -0.1,  1.0,  0.2,  0.0, -0.1],
            [ 0.0,  0.2, -0.2,  0.1,  0.2,  0.1,  0.2,  1.0,  0.4,  0.2],
            [ 0.2,  0.2, -0.2,  0.0,  0.2,  0.2,  0.0,  0.4,  1.0, -0.1],
            [-0.3, -0.1, -0.1,  0.0, -0.1, -0.3, -0.1,  0.2, -0.1, 1.0]])
    if name == 'pos_neg_strong':
        Sigma_Y = np.array([
            [ 1.0,  0.4, -0.3, -0.6,  0.7, -0.2,  0.4,  0.0,  0.2, -0.3],
            [ 0.4,  1.0, -0.6,  0.3,  0.3,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.3, -0.6,  1.0,  0.5, -0.2,  0.0, -0.2, -0.2, -0.2, -0.1],
            [-0.6,  0.3,  0.5,  1.0,  0.4,  0.2, -0.3,  0.1,  0.0,  0.0],
            [ 0.7,  0.3, -0.2,  0.4,  1.0,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.2,  0.2,  0.0,  0.2,  0.2,  1.0, -0.1,  0.1,  0.2, -0.3],
            [ 0.4, -0.3, -0.2, -0.3, -0.3, -0.1,  1.0,  0.2,  0.0, -0.1],
            [ 0.0,  0.2, -0.2,  0.1,  0.2,  0.1,  0.2,  1.0,  0.4,  0.2],
            [ 0.2,  0.2, -0.2,  0.0,  0.2,  0.2,  0.0,  0.4,  1.0, -0.1],
            [-0.3, -0.1, -0.1,  0.0, -0.1, -0.3, -0.1,  0.2, -0.1, 1.0]])
    if name == 'pos_neg_strong2':
        Sigma_Y = np.array([
            [ 1.0,  0.6, -0.5, -0.6,  0.7, -0.2,  0.4,  0.0,  0.2, -0.3],
            [ 0.6,  1.0, -0.6,  0.7,  0.6,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.5, -0.6,  1.0,  0.5, -0.5,  0.0, -0.2, -0.2, -0.2, -0.1],
            [-0.6,  0.7,  0.5,  1.0,  0.4,  0.2, -0.3,  0.1,  0.0,  0.0],
            [ 0.7,  0.6, -0.5,  0.4,  1.0,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.2,  0.2,  0.0,  0.2,  0.2,  1.0, -0.1,  0.1,  0.2, -0.3],
            [ 0.4, -0.3, -0.2, -0.3, -0.3, -0.1,  1.0,  0.2,  0.0, -0.1],
            [ 0.0,  0.2, -0.2,  0.1,  0.2,  0.1,  0.2,  1.0,  0.4,  0.2],
            [ 0.2,  0.2, -0.2,  0.0,  0.2,  0.2,  0.0,  0.4,  1.0, -0.1],
            [-0.3, -0.1, -0.1,  0.0, -0.1, -0.3, -0.1,  0.2, -0.1, 1.0]])
    if name == 'pos_neg_strong3':
        Sigma_Y = np.array([
            [ 1.0,  0.6, -0.5, -0.5,  0.4, -0.2,  0.4,  0.0,  0.2, -0.3],
            [ 0.6,  1.0, -0.6, -0.6,  0.6,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.5, -0.6,  1.0,  0.5, -0.5,  0.0, -0.2, -0.2, -0.2, -0.1],
            [-0.5, -0.6,  0.5,  1.0,  0.5,  0.2, -0.3,  0.1,  0.0,  0.0],
            [ 0.4,  0.6, -0.5,  0.5,  1.0,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.2,  0.2,  0.0,  0.2,  0.2,  1.0, -0.1,  0.1,  0.2, -0.3],
            [ 0.4, -0.3, -0.2, -0.3, -0.3, -0.1,  1.0,  0.2,  0.0, -0.1],
            [ 0.0,  0.2, -0.2,  0.1,  0.2,  0.1,  0.2,  1.0,  0.4,  0.2],
            [ 0.2,  0.2, -0.2,  0.0,  0.2,  0.2,  0.0,  0.4,  1.0, -0.1],
            [-0.3, -0.1, -0.1,  0.0, -0.1, -0.3, -0.1,  0.2, -0.1, 1.0]])
    if name == 'pos_neg_strong4':
        Sigma_Y = np.array([
            [ 1.0,  0.6, -0.5, -0.5,  0.4, -0.2,  0.4,  0.0,  0.2, -0.3],
            [ 0.6,  1.0, -0.6, -0.6,  0.6,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.5, -0.6,  1.0,  0.5, -0.5,  0.0, -0.2, -0.2, -0.2, -0.1],
            [-0.5, -0.6,  0.5,  1.0, -0.5,  0.2, -0.3,  0.1,  0.0,  0.0],
            [ 0.4,  0.6, -0.5, -0.5,  1.0,  0.2, -0.3,  0.2,  0.2, -0.1],
            [-0.2,  0.2,  0.0,  0.2,  0.2,  1.0, -0.1,  0.1,  0.2, -0.3],
            [ 0.4, -0.3, -0.2, -0.3, -0.3, -0.1,  1.0,  0.2,  0.0, -0.1],
            [ 0.0,  0.2, -0.2,  0.1,  0.2,  0.1,  0.2,  1.0,  0.4,  0.2],
            [ 0.2,  0.2, -0.2,  0.0,  0.2,  0.2,  0.0,  0.4,  1.0, -0.1],
            [-0.3, -0.1, -0.1,  0.0, -0.1, -0.3, -0.1,  0.2, -0.1, 1.0]])
    if name == 'block':
        Sigma_Y = np.eye(10)
        rho = 0.3
        Sigma_Y[4,2] = rho
        Sigma_Y[2,4] = rho
        Sigma_Y[1,3] = -rho
        Sigma_Y[3,1] = -rho
        Sigma_Y[0,2] = rho
        Sigma_Y[2,0] = rho
    if name == 'strong_same':
        Sigma_Y = 0.8*np.ones((10, 10)) + 0.2*np.eye(10)
    if name == 'AR_strong':
        rho = 0.8
        idx = np.arange(K_informed)
        Sigma_Y = rho ** np.abs(np.subtract.outer(idx, idx))
    if name == 'strong_same2':
        Sigma_Y = 0.7*np.ones((10, 10)) + 0.3*np.eye(10)
    if name == 'AR_strong2':
        rho = 0.7
        idx = np.arange(K_informed)
        Sigma_Y = rho ** np.abs(np.subtract.outer(idx, idx))
    if name == 'strong_same3':
        Sigma_Y = 0.6*np.ones((10, 10)) + 0.4*np.eye(10)
    if name == 'strong_same4':
        Sigma_Y = 0.25*np.ones((10, 10)) + 0.75*np.eye(10)
    if name == 'neg_same':
        Sigma_Y = -0.25*np.ones((10, 10)) + 1.25*np.eye(10)
    if name == 'AR_strong3':
        rho = 0.6
        idx = np.arange(K_informed)
        Sigma_Y = rho ** np.abs(np.subtract.outer(idx, idx))
        


    return Sigma_Y[:K_informed, :K_informed]


def baseline_params(name='pos_neg_1', beta_type='O'):
    params = {
        'N': 500,
        'D': 100,
        'M': 1,
        'K': 10,
        'beta': np.array([0.9, 0.7, 0.5, 0.3, 0.1]),
        'Sigma_Y':  generate_Sigma_Y(name, 5),
        'noise_to_signal_ratio': 1/10,
        'Y_distribution': 'normal'        
    }
    if beta_type == 'E':
        params['beta'] = np.array([0.8, 0.6, 0.4, 0.2, 0.0])
    if beta_type == 'O':
        params['beta'] = np.array([0.9, 0.7, 0.5, 0.3, 0.1])
    if beta_type == 'S':
        params['beta'] = np.array([0.9, 0.9, 0.9, 0.9, 0.9])
    if beta_type == 'W':
        params['beta'] = np.array([0.3, 0.3, 0.3, 0.3, 0.3])
    if beta_type == 'H':
        # params['beta'] = np.array([0.5, 0.6, 0.7, 0.8, 0.9])
        params['beta'] = np.array([0.9, 0.8, 0.7, 0.6, 0.5])
    if beta_type == 'M':
        # params['beta'] = np.array([0.3, 0.45, 0.6, 0.75, 0.9])
        params['beta'] = np.array([0.9, 0.75, 0.6, 0.45, 0.3])
    if beta_type == 'M2':
        params['beta'] = np.array([0.8, 0.65, 0.5, 0.35, 0.2])
    return params

def vary_alpha(name, n_params=5, beta_type='O'):
    params_list = []
    Sigma_Y = generate_Sigma_Y(name=name, K_informed=n_params)
    for i in range(n_params):
        params = baseline_params(name, beta_type)
        params['Sigma_Y'] = (n_params-i-1)/(n_params-1)*np.eye(n_params) + i/(n_params-1)*Sigma_Y
        params_list.append(params)

    return params_list

# def vary_beta(name, n_params=5, beta_type='S'):
#     params_list = []
#     params = baseline_params(name, beta_type)
#     beta = 1*params['beta']
#     for i in range(n_params):
#         params = baseline_params(name, beta_type)
#         diff = (np.min(beta) - 0.1)/(n_params-1)
#         params['beta'] = beta - (n_params - i - 1)*diff #np.ones(n_params)/10 + (i+1)/(n_params)*(beta - np.ones(n_params)*np.min(beta))
#         params['beta'][params['beta'] < 0.1] = 0.1
#         params_list.append(params)

#     return params_list

def vary_beta(name, n_params=5, beta_type='S'):
    params_list = []
    params = baseline_params(name, beta_type)
    beta = 1*params['beta']
    scaling = np.linspace(0.1/np.min(beta), 1, n_params)
    for i in range(n_params):
        params = baseline_params(name, beta_type)
        params['beta'] = beta * scaling[i] #np.ones(n_params)/10 + (i+1)/(n_params)*(beta - np.ones(n_params)*np.min(beta))
        params['beta'][params['beta'] < 0.1] = 0.1
        params_list.append(params)

    return params_list

def vary_N(name, n_params=5, beta_type='O'):
    params_list = []
    for i in [50, 100, 250, 500, 750, 1000, 1500, 2000]:
        params = baseline_params(name, beta_type)
        params['N'] = i
        params_list.append(params)

    return params_list

def vary_noise(name, n_params=5, beta_type='O'):
    params_list = []
    for i in [1/100, 0.05, 0.1, 0.15, 0.2]:
        params = baseline_params(name, beta_type)
        params['noise_to_signal_ratio'] = i
        params_list.append(params)

    return params_list