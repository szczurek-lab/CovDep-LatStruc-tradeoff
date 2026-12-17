import numpy as np
import scipy as scp
from scipy.optimize import linear_sum_assignment

def kabsch_rotation(Z_full, Y):
    """
    Builds a K x K target matrix whose first P columns are corr(Z, Y) and
    whose remaining columns are zero, then solves the orthogonal Procrustes
    problem to obtain R = V U^T (with H = U S V^T). Returns Z_full @ R.T.
    """
    N, K = Z_full.shape
    P = Y.shape[1]
    # Pearson corr K x P (NaN-safe column-by-column)
    corr = np.zeros((K, P))
    Zc = (Z_full - np.nanmean(Z_full, axis=0)) / (np.nanstd(Z_full, axis=0) + 1e-12)
    Yc = (Y - np.nanmean(Y, axis=0)) / (np.nanstd(Y, axis=0) + 1e-12)
    for i in range(K):
        for j in range(P):
            mask = ~np.isnan(Yc[:, j]) & ~np.isnan(Zc[:, i])
            if mask.sum() < 2:
                corr[i, j] = 0.0
            else:
                corr[i, j] = float(np.corrcoef(Zc[mask, i], Yc[mask, j])[0, 1])
    H = np.zeros((K, K))
    H[:, :P] = corr
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    return Z_full @ R.T

def hungarian_match(Z, Y):
    """
    Match P columns of Y to P columns of Z (P <= K) via Hungarian on |corr|.
    Returns indices `cols` and signs `signs` such that
    Z_matched = Z[:, cols] * signs has Z_matched[:, p] paired with Y[:, p].
    """
    P = Y.shape[1]
    K = Z.shape[1]
    # corr matrix K x P
    Zc = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
    Yc = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    C = (Zc.T @ Yc) / Z.shape[0]              # K x P
    # maximize sum of |corr| -> minimize negative
    row_ind, col_ind = linear_sum_assignment(-np.abs(C))
    cols = np.empty(P, dtype=int)
    for r, c in zip(row_ind, col_ind):
        cols[c] = r
    signs = np.sign(C[cols, np.arange(P)])
    signs[signs == 0] = 1.0
    return cols, signs

def evaluate(Z_inf, Y):
    """
    Z_inf: N x P, already matched to Y columnwise.
    Returns (avg |corr(z_p, y_p)|, ||corr(Z_inf) - I||_F, 
             avg variance explained per factor, variance explained,
             {corr, var expl per factor}).
    """
    P = Y.shape[1]
    N = Z_inf.shape[0]
    # diagonal correlations
    Zs = (Z_inf - Z_inf.mean(0)) / (Z_inf.std(0) + 1e-12)
    Ys = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    diag_corr = np.mean(Zs * Ys, axis=0)
    corr_all = np.abs(diag_corr)
    avg_corr = float(np.mean(corr_all))
    # corr matrix of Z_inf
    Cz = np.corrcoef(Z_inf, rowvar=False)
    frob = float(np.linalg.norm(Cz - np.eye(P), ord='fro'))

    return avg_corr, frob

def compute_T_from_cov(Sigma_Z, Sigma_ZY, lam):
    """
    Closed-form transformation T_lambda and T_ex given P x P covariances directly.
    """
    cov_z = Sigma_Z
    cov_z_y = Sigma_ZY
    p = cov_z.shape[0]
    if lam >= 0:
        cov_z_inv_sqrtm = np.linalg.inv(scp.linalg.sqrtm(cov_z))
        ##############
        # A_0 = (cov_z_inv_sqrtm @ cov_z_y)
        # Q_0 = A_0 @ np.linalg.inv(scp.linalg.sqrtm(A_0.T @ A_0))
        # T_0 = Q_0 @ cov_z_inv_sqrtm
        M = cov_z_inv_sqrtm @ cov_z_y
        U, s, Vt = np.linalg.svd(M)
        Q_0 = U @ Vt  
        T_0 = Q_0.T @ cov_z_inv_sqrtm
        ##############

        cov_z_y_0 = T_0 @ cov_z_y

        T_tmp = (lam*cov_z_y_0 + (1 - lam)*np.eye(p)).T
        T_lambda = (T_tmp.T/np.sqrt(np.sum(T_tmp**2, axis=1))).T @ T_0

        cov_z_lambda = T_lambda @ cov_z @ T_lambda.T
        cov_z_y_lambda = T_lambda @ cov_z_y

        cov_z_output = cov_z_lambda
        cov_z_y_output = cov_z_y_lambda
        T_output = T_lambda

    if lam < -0.99:
        # cov_z_inv_sqrtm = np.real(scp.linalg.fractional_matrix_power(cov_z, -1/2))
        cov_z_inv_sqrtm = np.linalg.inv(scp.linalg.sqrtm(cov_z))

        ##############
        # A_0 = (cov_z_inv_sqrtm @ cov_z_y)
        # Q_0 = A_0 @ np.linalg.inv(scp.linalg.sqrtm(A_0.T @ A_0))
        # T_0 = Q_0 @ cov_z_inv_sqrtm
        M = cov_z_inv_sqrtm @ cov_z_y
        U, s, Vt = np.linalg.svd(M)
        Q_0 = U @ Vt  
        T_0 = Q_0.T @ cov_z_inv_sqrtm
        ##############

        # cov_z_y_0 = T_0 @ cov_z_y
        # cov_z_y_0_inv = np.linalg.inv(cov_z_y_0).T
        # T_ex = (cov_z_y_0_inv.T/np.sqrt(np.sum(cov_z_y_0_inv**2, axis=1))).T
        cov_z_y_0 = T_0 @ cov_z_y
        cov_z_y_0_inv = np.linalg.pinv(cov_z_y_0).T # np.real(scp.linalg.fractional_matrix_power(cov_z_y_0, -1)).T #np.linalg.inv(cov_z_y_0).T
        T_ex = (cov_z_y_0_inv.T/np.sqrt(np.sum(cov_z_y_0_inv**2, axis=1))).T @ T_0


        cov_z_ex = T_ex @ cov_z @ T_ex.T
        cov_z_y_ex = T_ex @ cov_z_y

        cov_z_output = cov_z_ex
        cov_z_y_output = cov_z_y_ex
        T_output = T_ex
    
    return T_output


    # P = Sigma_Z.shape[0]
    # Sigma_Z_inv_half = np.linalg.inv(scipy.linalg.sqrtm(Sigma_Z))#np.real(scipy.linalg.fractional_matrix_power(Sigma_Z, -0.5))
    # M = Sigma_Z_inv_half @ Sigma_ZY
    # U, _, Vt = np.linalg.svd(M)
    # Q = U @ Vt #Vt.T @ U.T# U @ Vt
    # T0 = Q.T @ Sigma_Z_inv_half
 
    # if np.abs(lam) <= 1e-9:
    #     return T0
 
    # Sigma_tZY = T0 @ Sigma_ZY
    # T_lam = np.zeros((P, P))
    # eye = np.eye(P)
    # for p in range(P):
    #     a_p = Sigma_tZY[:, p]
    #     e_p = eye[:, p]
    #     v = lam * a_p + (1 - lam) * e_p
    #     nrm = np.linalg.norm(v)
    #     T_lam[p, :] = v / (nrm) #+ 1e-12)

    # if lam == -1:
    #     cov_z = Sigma_Z
    #     cov_z_y = Sigma_ZY
    #     cov_z_inv_sqrtm = np.linalg.inv(scp.linalg.sqrtm(cov_z))

    #     ##############
    #     # A_0 = (cov_z_inv_sqrtm @ cov_z_y)
    #     # Q_0 = A_0 @ np.linalg.inv(scp.linalg.sqrtm(A_0.T @ A_0))
    #     # T_0 = Q_0 @ cov_z_inv_sqrtm
    #     M = cov_z_inv_sqrtm @ cov_z_y
    #     U, s, Vt = np.linalg.svd(M)
    #     Q_0 = U @ Vt  
    #     T_0 = Q_0.T @ cov_z_inv_sqrtm
    #     ##############

    #     # cov_z_y_0 = T_0 @ cov_z_y
    #     # cov_z_y_0_inv = np.linalg.inv(cov_z_y_0).T
    #     # T_ex = (cov_z_y_0_inv.T/np.sqrt(np.sum(cov_z_y_0_inv**2, axis=1))).T
    #     cov_z_y_0 = T_0 @ cov_z_y
    #     cov_z_y_0_inv = np.linalg.pinv(cov_z_y_0).T # np.real(scp.linalg.fractional_matrix_power(cov_z_y_0, -1)).T #np.linalg.inv(cov_z_y_0).T
    #     T_ex = (cov_z_y_0_inv.T/np.sqrt(np.sum(cov_z_y_0_inv**2, axis=1))).T @ T_0


    #     # cov_z_ex = T_ex @ cov_z @ T_ex.T
    #     # cov_z_y_ex = T_ex @ cov_z_y

    #     # cov_z_output = cov_z_ex
    #     # cov_z_y_output = cov_z_y_ex
    #     # T_output = T_ex
    #     T_lam = (cov_z_y_0_inv.T/np.sqrt(np.sum(cov_z_y_0_inv**2, axis=1))).T


    # return T_lam @ T0
 
 
def compute_T_from_sample(Z_inf, Y, lam):
    """
    T_lambda based on SAMPLE covariances of (Z_inf, Y).

    lam = -1 for T_ex
 
    Returns T (P x P) such that Z_new = Z_inf @ T.T is the transformed
    representation.
    """
    # standardize so the unit-variance assumption holds on the inputs,
    # matching the model's framing
    Z_c = (Z_inf - Z_inf.mean(0)) / (Z_inf.std(0))
    Y_c = (Y - Y.mean(0)) / (Y.std(0))
    N = Z_inf.shape[0]
    Sigma_Z = (Z_c.T @ Z_c) / (N - 1)
    Sigma_ZY = (Z_c.T @ Y_c) / (N - 1)
    return compute_T_from_cov(Sigma_Z, Sigma_ZY, lam)

def compute_T_and_cov_from_model(beta, Sigma_Y, type, par_lambda=None):

    p = beta.shape[0]

    cov_z = np.outer(beta, beta)*Sigma_Y + np.diag(1 - beta**2)
    cov_z_y = np.outer(beta, np.ones(p))*Sigma_Y

    if type == 'generative':
        cov_z_output = cov_z
        cov_z_y_output = cov_z_y
        T_output = np.eye(p)

    if type == 'T_0':
        type = 'T_lambda'
        par_lambda = 0

    if type == 'T_1':
        type = 'T_lambda'
        par_lambda = 1

    if type == 'T_lambda':
        #par_lambda not None
        cov_z_inv_sqrtm = np.real(scp.linalg.fractional_matrix_power(cov_z, -1/2)) #np.linalg.inv(scp.linalg.sqrtm(cov_z))
        cov_z_inv_sqrtm = np.linalg.inv(scp.linalg.sqrtm(cov_z))


        ##############
        # A_0 = (cov_z_inv_sqrtm @ cov_z_y)
        # Q_0 = A_0 @ np.linalg.inv(scp.linalg.sqrtm(A_0.T @ A_0))
        # T_0 = Q_0 @ cov_z_inv_sqrtm
        M = cov_z_inv_sqrtm @ cov_z_y
        U, s, Vt = np.linalg.svd(M)
        Q_0 = U @ Vt  
        T_0 = Q_0.T @ cov_z_inv_sqrtm
        ##############

        cov_z_y_0 = T_0 @ cov_z_y

        T_tmp = (par_lambda*cov_z_y_0 + (1 - par_lambda)*np.eye(p)).T
        T_lambda = (T_tmp.T/np.sqrt(np.sum(T_tmp**2, axis=1))).T @ T_0

        cov_z_lambda = T_lambda @ cov_z @ T_lambda.T
        cov_z_y_lambda = T_lambda @ cov_z_y

        cov_z_output = cov_z_lambda
        cov_z_y_output = cov_z_y_lambda
        T_output = T_lambda

    if type == 'T_ex':
        # cov_z_inv_sqrtm = np.real(scp.linalg.fractional_matrix_power(cov_z, -1/2))
        cov_z_inv_sqrtm = np.linalg.inv(scp.linalg.sqrtm(cov_z))

        ##############
        # A_0 = (cov_z_inv_sqrtm @ cov_z_y)
        # Q_0 = A_0 @ np.linalg.inv(scp.linalg.sqrtm(A_0.T @ A_0))
        # T_0 = Q_0 @ cov_z_inv_sqrtm
        M = cov_z_inv_sqrtm @ cov_z_y
        U, s, Vt = np.linalg.svd(M)
        Q_0 = U @ Vt  
        T_0 = Q_0.T @ cov_z_inv_sqrtm
        ##############

        # cov_z_y_0 = T_0 @ cov_z_y
        # cov_z_y_0_inv = np.linalg.inv(cov_z_y_0).T
        # T_ex = (cov_z_y_0_inv.T/np.sqrt(np.sum(cov_z_y_0_inv**2, axis=1))).T
        cov_z_y_0 = T_0 @ cov_z_y
        cov_z_y_0_inv = np.linalg.pinv(cov_z_y_0).T # np.real(scp.linalg.fractional_matrix_power(cov_z_y_0, -1)).T #np.linalg.inv(cov_z_y_0).T
        T_ex = (cov_z_y_0_inv.T/np.sqrt(np.sum(cov_z_y_0_inv**2, axis=1))).T @ T_0


        cov_z_ex = T_ex @ cov_z @ T_ex.T
        cov_z_y_ex = T_ex @ cov_z_y

        cov_z_output = cov_z_ex
        cov_z_y_output = cov_z_y_ex
        T_output = T_ex


    cov_zy_output = np.zeros((2*p, 2*p))
    cov_zy_output[:p, :p] = Sigma_Y
    cov_zy_output[p:, :p] = cov_z_y_output
    cov_zy_output[:p, p:] = cov_z_y_output.T
    cov_zy_output[p:, p:] = 1*cov_z_output

    results = {
        'T': T_output,
        'Sigma_Z': cov_z_output,
        'Sigma_Z_Y': cov_z_y_output,
        'Sigma_ZY': cov_zy_output

    }




    return results