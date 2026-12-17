from tqdm import tqdm
from sklearn.decomposition import PCA
import warnings
from .FA_model import *
from .utils import *

from scipy.stats import pearsonr
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import Ridge
import copy


class FAModel(FA):
    def __init__(self, X, K, Y=None, seed=None, *args, **kwargs):

        if seed is not None:
            self.seed = seed
            np.random.seed(self.seed)
        else:
            self.seed=None

        self.__assign_and_check(X, K, Y)        

        super(FAModel, self).__init__(X, self.N, self.M, self.K, self.D, P=self.P, Y=self.Y)


    def pretrain(self, fa_max_iter=100):
        print('Pretraining FA')
        # PCA training
        pca_pretrain = PCA(n_components=self.K, whiten=True)
        blocks = [zscore(self.nodelist_view[m].data) for m in range(self.M)]
        X = np.hstack(blocks)
        X = np.nan_to_num(X)
        factors_pca = zscore(pca_pretrain.fit_transform(X))
        
        fa_pretrain = FA(self.X, self.N, self.M, self.K, self.D, 
                         P=0, Y=None, seed=self.seed)
        fa_pretrain.MB()
        fa_pretrain.node_z.vi_mu = factors_pca
        for iter in tqdm(range(fa_max_iter), desc="FA with factors coming from PCA fitted"):
            fa_pretrain.update(update_mu_k=False, update_mu_p=False)

        for iter in tqdm(range(fa_max_iter), desc="FA pretrain"):
            fa_pretrain.update()

        if self.P > 0:
            factors_fa_std = zscore(fa_pretrain.node_z.vi_mu)
            factors_transformed = self.__transformation(factors_fa_std, self.Y)

            self.node_z.vi_mu = zscore(factors_transformed)
            
            self.node_beta.beta = 1*np.diag(1*pairwise_nan_corr_2(self.get_latent_factors()[:,:self.P], self.Y))
            self.node_beta.beta = np.clip(self.node_beta.beta , 0.1, 0.9)
            self.node_beta.Sigma_beta = np.diag(1 - self.node_beta.beta**2)

            for iter in tqdm(range(fa_max_iter), desc="FA aligned factor-cov fitted"):
                self.update(update_mu_k=True, update_mu_p=False)

    def fit(self, max_iter=2000, elbo_tres=1e-7, pretrain=True, max_iter_pretrain=250, remember_train=True):#,update_ind=False):

        if self._first_fit:
            self.MB()

            # pretrain
            if pretrain:
                self.pretrain(fa_max_iter=max_iter_pretrain)

            if remember_train:
                self.update_train_stats()

            # for m in range(self.M):
            #     self.nodelist_tau[m].E_tau = 0
            self.update()#update_ind=update_ind)
            self.ELBO()
            self.training_elbo.append(self.elbo)

            self._elbo_first = np.abs(self.training_elbo[-1])           

            self._first_fit = False

        print('Fitting FA model')
        for iter in tqdm(range(max_iter)):
            # for m in range(self.M):
            #     self.nodelist_tau[m].E_tau = 0
            self.update()#update_ind=update_ind)
            self.ELBO()
            self.training_elbo.append(self.elbo)
            if remember_train:
                self.update_train_stats()  
            relative_change = (np.abs(self.training_elbo[-1] - self.training_elbo[-2])/self._elbo_first)
            if relative_change < elbo_tres:
                print(f"ELBO converged (relative change: {relative_change:.2e})")
                break


    def fine_tune(self, lambda_T, max_iter=100, remember_train=True, elbo_tres=0):

        lambda_T = np.round(lambda_T, 2)

        if lambda_T not in self.lambdas:

            if not self._last_fit:
                self._last_fit  = True
                self.fitted_copy = copy.deepcopy(self)


            fa_lambda = copy.deepcopy(self.fitted_copy)

            T_lambda = self.__compute_T(lambda_T)
            # print(T_lambda.round(2))
            fa_lambda.node_beta.lambda_T = lambda_T
            fa_lambda.node_beta.T = T_lambda
            fa_lambda.node_beta.T_inv = np.linalg.pinv(fa_lambda.node_beta.T)
            # fa_lambda.node_beta.T_inv = np.linalg.inv(fa_lambda.node_beta.T)

            fa_lambda.node_z.vi_mu[:,:self.P] = np.dot(fa_lambda.node_z.vi_mu[:,:self.P], T_lambda)       

            fa_lambda.update(update_mu_p = False)
            fa_lambda.ELBO()
            fa_lambda.training_elbo.append(fa_lambda.elbo)
            fa_lambda._elbo_first = np.abs(fa_lambda.training_elbo[-1])

            for iter in tqdm(range(max_iter)):
                fa_lambda.update(update_mu_p = False)
                fa_lambda.ELBO()
                fa_lambda.training_elbo.append(fa_lambda.elbo)
                if remember_train:
                    fa_lambda.update_train_stats()
                relative_change = (np.abs(fa_lambda.training_elbo[-1] - fa_lambda.training_elbo[-2])/fa_lambda._elbo_first)
                if relative_change < elbo_tres:
                    print(f"ELBO converged (relative change: {relative_change:.2e})")
                    break

            self.lambdas.append(lambda_T)
            self.FA_transformed[float(lambda_T)] = {
                'model': fa_lambda,
                'elbo': fa_lambda.training_elbo,
                'training_stats':fa_lambda.training_stats
            }
        else:
            print('already there')
        
                        
    # Point estimators
    def get_latent_factors(self):
        return self.node_z.vi_mu

    def get_loadings(self, m):
        return self.nodelist_w[m].E_w
    
    def get_predictions_FA(self, m):
        return self.nodelist_w[m].E_w_z
    
    def get_beta(self):
        if self.P > 0:
            return self.node_beta.beta
        else:
            return None
    
    def get_variance_explained_factor(self):
        return self.variance_explained_per_factor()
    
    def get_variance_explained_view(self):
        return self.variance_explained_per_view()
    
    # def get_variance_explained_model(self):
    #     return self.variance_explained_per_factor()
    
    def __assign_and_check(self, X, K, Y):

        self.X = X 
        self.K = K

        # M
        self.M = len(self.X)

        # N
        self.N = self.X['M0'].shape[0]

        # D
        D = []
        for m in range(self.M):
            D.append(self.X['M'+str(m)].shape[1])
        self.D = D

        # P and Y
        if Y is not None:
            Y_std = Y.std(axis=0)  # shape (p,)

            if not np.allclose(Y_std, 1):
                warnings.warn(
                        f"Standard deviations of Ys are not all 1."
                        f"Scaling Y.",
                        UserWarning
                )
                Y = Y / Y_std
            self.Y = Y
            self.P = self.Y.shape[1]
            self.lambdas = []
            self.FA_transformed = {}
        else:
            self.Y = None
            self.P = 0

        self.training_stats = {
                'beta': [],
                'beta_zero': [],
                'cor_zy': []
            }
        
        self.training_elbo = []
        self._first_fit = True
        self._last_fit = False

    def __compute_T(self, lambda_T):
        """Return T such that z_new = z @ T   (i.e., row-wise) implements
        transformed_z = T_lambda @ z (col-wise).  So T = T_lambda.T."""
        P = self.P
        beta = self.node_beta.beta
        Sigma_Y = self.node_y.Sigma_y
        D_beta  = np.diag(beta)
        Sigma_Z  = D_beta @ Sigma_Y @ D_beta + np.diag(1 - beta**2)
        Sigma_ZY = D_beta @ Sigma_Y

        # Procrustes-optimal T_0: maximizes tr(T Sigma_ZY) s.t. T Sigma_Z T^T = I.
        Sigma_Z_inv_half = np.real(scipy.linalg.fractional_matrix_power(Sigma_Z, -0.5))
        U, _, Vt = np.linalg.svd(Sigma_Z_inv_half @ Sigma_ZY)
        Q = Vt.T @ U.T                              # the Procrustes max
        T0 = Q @ Sigma_Z_inv_half                   # P x P, whitens Z

        if lambda_T <= 1e-9:
            T_lambda = T0
        else:
            # In whitened space: row p of T_1^* is normalized column p of T0 Sigma_ZY.
            Sigma_tZY = T0 @ Sigma_ZY
            T_white = np.zeros((P, P))
            for p in range(P):
                v = lambda_T * Sigma_tZY[:, p] + (1 - lambda_T) * np.eye(P)[:, p]
                T_white[p, :] = v / (np.linalg.norm(v) + 1e-12)
            T_lambda = T_white @ T0                 # full transformation

        # Caller does Z @ T_lambda, which means transformed_row = row @ T_lambda
        #   = (T_lambda^T @ row.T)^T.
        # To realize "transformed_z = T_lambda z", return T_lambda^T.
        return T_lambda.T

    # def __compute_T(self, lambda_T):

    #     sigma_z = np.dot(np.dot(np.diag(self.node_beta.beta), self.node_y.Sigma_y), np.diag(self.node_beta.beta).T) + self.node_beta.Sigma_beta
    #     R = self.__rotation_R(np.dot(np.diag(self.node_beta.beta), self.node_y.Sigma_y))
    #     # sigma_z_inv_sqrt = np.dot(np.linalg.inv(scipy.linalg.sqrtm(sigma_z)), R)
    #     sigma_z_inv_sqrt = np.dot(R,np.linalg.inv(scipy.linalg.sqrtm(sigma_z)))
    #     # sigma_z_inv_sqrt = np.linalg.inv(scipy.linalg.sqrtm(sigma_z))

    #     beta_sigma_z = np.dot(np.diag(self.node_beta.beta), sigma_z_inv_sqrt.T)
    #     M = np.dot(np.dot(beta_sigma_z, self.node_y.Sigma_y), beta_sigma_z.T)
    #     # norms = np.linalg.norm(M, axis=1)
    #     # mat1 = (M.T / norms).T

    #     norms = np.linalg.norm(M, axis=1)
    #     mat1 = (M.T / norms).T

    #     # print(np.dot(mat1, mat1.T))

    #     # print('T_max ' , mat1.round(3))
    #     # # print('values', eigenvalues)
    #     # print('T_ind ' , sigma_z_inv_sqrt.round(3))

    #     mat1_lambda = lambda_T*mat1 + (1 - lambda_T)*np.eye(self.P)
    #     # sigma_mult = np.dot(mat1_lambda, sigma_z_inv_sqrt) 
    #     sigma_mult = np.dot(sigma_z_inv_sqrt, mat1_lambda) 
    #     # sigma_mult = self.lambda_max*np.dot(sigma_z_inv_sqrt, mat1)  + (1 - self.lambda_max)*sigma_z_inv_sqrt

    #     sigma_z_hat = np.dot(sigma_mult, np.dot(self.node_beta.Sigma_beta, sigma_mult.T)) 
    #     # print('sigma_z_hat ' , sigma_z_hat.round(3))

    #     norms = np.linalg.norm(sigma_mult, axis=1)
    #     sigma_mult = (sigma_mult.T / norms).T
        
    #     return sigma_mult.T

    def __rotation_R(self, mat):

        H = mat
        U, S, Vt = np.linalg.svd(H)
        # print('detU ', np.linalg.det(U))
        # print('detV ', np.linalg.det(Vt))
        R = np.dot(Vt.T, U.T)
        
        return R


    def __transformation(self, z, y):

        k=z.shape[1]
        ik=y.shape[1]

        R = np.zeros((k,k))

        for i in range(ik):
            mod = LinearRegression(fit_intercept=False)

            mod.fit(X=z[~np.isnan(y[:,i]),:], y=y[~np.isnan(y[:,i]),i])
            
            R[i,:] = mod.coef_
            R[i,:] = R[i,:]/np.sqrt(np.sum(R[i,:]**2))

        Q, R2 = np.linalg.qr(R[:ik,:].T, mode='complete')


        Q_given = Q[:, :ik]
        Q_completed = Q[:, ik:]

        R[ik:,:] = Q_completed.T  
        
        z_rot = np.dot(R, z.T).T

        return z_rot

    def update_train_stats(self):

        self.training_stats['beta'].append(1.0*self.node_beta.beta)
        self.training_stats['beta_zero'].append(1.0*self.node_beta.beta_zero)
        self.training_stats['cor_zy'].append(pairwise_nan_corr_2(self.get_latent_factors(), self.Y))





