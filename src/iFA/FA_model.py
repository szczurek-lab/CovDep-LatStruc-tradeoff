"""
This module provides Factor Analysis with covariates model with all the nodes.
"""
import numpy as np
from scipy.special import beta, gamma, digamma, gammaln, betaln
import scipy
from .utils import *
from scipy.stats import pearsonr
EPS = 1e-20
EPSbeta = 0.01

from sklearn.linear_model import LinearRegression


class nodeFA_general():
    """
    Class to store const. of a FA model.
    """
    def __init__(self, N, K, P, D, M):

        self.N = N
        self.K = K
        self.P = P
        self.D = D
        self.M = M

class nodeFA_y(nodeFA_general):
    """
    Class to store covariates (N times P)
    """
    def __init__(self, y, general_params):
        super().__init__(**general_params)
        self.y = y
        if y is not None:
            self.Sigma_y = pairwise_nan_corr(y)
            if not np.allclose(np.diag(self.Sigma_y), 1):
                warnings.warn("y not scaled; scaling y", RuntimeWarning)

                self.y = self.y / np.nanstd(self.y, axis=0)
                self.Sigma_y = pairwise_nan_corr(self.y)
        else:
            self.Sigma_y = np.empty((0,0))

class nodeFA_beta(nodeFA_general):
    """
    Class to define beta parameters.
    """
    def __init__(self, general_params):
        super().__init__(**general_params)
        self.beta = (1 - EPSbeta)*np.ones(self.P)
        self.beta_zero = np.zeros(self.P)

        self.Sigma_beta = np.diag(1 - self.beta**2)
        self.Sigma_beta_inv = np.diag(1/(1 - self.beta**2))

        self.lambda_T = None
        self.T = np.eye(self.P)
        self.T_inv = np.eye(self.P)        

    def MB(self, node_y, node_z):
        self.y_node = node_y
        self.z_node = node_z

    def update(self, update_beta=True, update_params=True):

        if self.P == 0 or not update_beta:
            return

        E_z = np.dot(self.z_node.E_z[:,:self.P], self.T_inv.T)
        S_zz = np.diag(np.dot(np.dot(self.T_inv, np.diag(np.diag(self.z_node.vi_var_p))), self.T_inv.T))
        E_z2 = S_zz + E_z**2

        for p in range(self.P):
            y_p = self.y_node.y[:, p]
            mask = ~np.isnan(y_p)
            n_p = int(mask.sum())

            self.beta[p], self.beta_zero[p] = self._update_p(y=y_p[mask], Ez=E_z[mask, p], Ez2=E_z2[mask, p])

        self.Sigma_beta = np.diag(1 - self.beta**2)
        self.Sigma_beta_inv = np.diag(1/(1 - self.beta**2))
    
    def _update_p(self, y, Ez, Ez2):
        n = y.shape[0]
        y_bar = y.mean()
        Ez_bar = Ez.mean()
        C_zy = float(np.sum((Ez - Ez_bar) * (y - y_bar)))
        S_zz = float(np.sum(Ez2) - n * Ez_bar ** 2)

        beta_init = C_zy / np.sqrt(S_zz)
        beta_init = np.clip(beta_init, EPSbeta, 1 - EPSbeta)

        result = scipy.optimize.minimize_scalar(
            self._neg_elbo,
            args=(n, C_zy, S_zz),
            bounds=(EPSbeta, 1 - EPSbeta),
            method='bounded',
            options={'xatol': 1e-7},
        )
        if result.success:
            beta_p = float(np.clip(result.x, EPSbeta, 1-EPSbeta))
        else:
            warnings.warn(
                "beta update: bounded minimisation did not converge"
                "moment estimate used instead", RuntimeWarning,
            )
            beta_p = beta_init

        beta_zero_p = Ez.mean() - beta_p * y.mean()
        return beta_p, beta_zero_p
    
    @staticmethod
    def _neg_elbo(beta, n, C_zy, S_zz):
        """
        Negative ELBO contribution for one p, up to additive constants.

            L_p(beta) = -n/2 * log(1 - beta**2)
                       - (S_zz - 2 beta C_zy + beta**2 n) / (2 (1 - beta**2))
            return -L_p
        """
        one_minus_b2 = 1.0 - beta * beta
        log_term = 0.5 * n * np.log(one_minus_b2)
        quad_term = (S_zz - 2.0 * beta * C_zy + beta ** 2 * n) / (2.0 * one_minus_b2)
        return -(-log_term - quad_term)  


class nodeFA_z(nodeFA_general):
    """
    Class to define Z node (n times k)
    """
    def __init__(self, vi_mu, vi_var, general_params):
        super().__init__(**general_params)

        self.vi_mu = vi_mu
        self.vi_var = vi_var
        self.vi_var_p = np.eye(self.P)
        self.vi_var_p_diag = np.ones(self.P)

        self.update_params()

        self.elbo = 0

    def MB(self, view_list, w_list, tau_list, y=None, beta=None):
        self.view_node = view_list
        self.w_node = w_list
        self.tau_node = tau_list
        self.y_node = y
        self.beta = beta

    def update(self, update_p=True, update_mu_p=True, update_mu_k=True, update_ind=False):

        if update_p:
            if self.P > 0:
                self._update_p(update_mu=update_mu_p, update_ind=update_ind)
                self.update_params()

        for k in range(self.P, self.K):
            self._update_k(k, update_mu=update_mu_k)
            self.update_params()        
        
        for m in range(self.M):
            self.w_node[m].update_params_z()
            self.tau_node[m].update_params_w_z()


    def _update_p(self, update_mu=True, update_ind=False):

        if update_ind:
            
            self.vi_var_p = np.eye(self.P)
            self.vi_var_p_diag = np.ones(self.P)
            for p in range(self.P):
                k=p
                vi_mu_new = np.zeros(self.N)
                vi_var_new = np.zeros(self.N)

                for m in range(self.M):

                    # VI var
                    vi_var_new += np.ma.dot(self.tau_node[m].E_tau, self.w_node[m].E_w_squared[:,k])

                    # VI mu
                    resid = self.view_node[m].data - np.dot(self.w_node[m].E_w, self.E_z.T).T
                    partial_resid = (resid + np.outer(self.w_node[m].E_w[:,k], self.E_z[:,k]).T)
                    
                    vi_mu_new += np.ma.sum(self.tau_node[m].E_tau*self.w_node[m].E_w[:,k]*partial_resid, axis=1)


                # VI var:
                # prior variance of Z equals 1
                precision_beta = self.beta.Sigma_beta_inv[p,p]
                vi_var_new = 1/(vi_var_new + precision_beta)
                #vi_var_new = vi_var_new*np.ones(self.N)

                # VI mu
                y_tmp = 1*self.y_node.y
                y_tmp[np.isnan(y_tmp)] = 0
                vi_mu_new += self.beta.Sigma_beta_inv[p,p]*(y_tmp[:,p]*self.beta.beta[p]+self.beta.beta_zero[p])
                vi_mu_new = vi_mu_new * vi_var_new

                # update mu, var and other internal params
                if update_mu:
                    self.vi_mu[:,p] = vi_mu_new
                self.vi_var[:,p] = vi_var_new
                self.vi_var_p[p,p] = vi_var_new[0]
                self.vi_var_p_diag[p] = vi_var_new[0]
                
        else:
            E_tau_md = []
            precision_data = np.zeros(shape=(self.P, self.P))
            vi_var_new = np.zeros(shape=(self.P, self.P))

            for m in range(self.M):
                # simplification: we ignore the fact that tau may depend on n when there are missing values
                # we use the same values (not nans) across all n (as usuall, just some of them where nans)
                E_tau_md.append(np.mean(self.tau_node[m].E_tau, axis=0))

                W_dp = self.w_node[m].E_w[:, :self.P]                
                W2_dp = self.w_node[m].E_w_squared[:, :self.P]        

                # off-diagonal: sum_d <w_dp><w_dq>, diagonal: sum_d <w_dp^2>
                E_W_dp_E_W_dq = np.dot(((self.w_node[m].E_w[:, :self.P].T * E_tau_md[m])), self.w_node[m].E_w[:, :self.P]) # sum_d <w_dp><w_dq>
                np.fill_diagonal(E_W_dp_E_W_dq, 0.0) # delete <w_dp><w_dp>
                E_W_dp_squared = (self.w_node[m].E_w_squared[:, :self.P].T * E_tau_md[m]).sum(axis=1) # add proper second moments: sum_d <w_dp^2>
                precision_data += E_W_dp_E_W_dq + np.diag(E_W_dp_squared)

            precision_beta = np.dot(np.dot(self.beta.T_inv, self.beta.Sigma_beta_inv), self.beta.T_inv.T)
            vi_var_new = np.linalg.pinv(precision_beta + precision_data)
            self.vi_var_p = vi_var_new
            self.vi_var_p_diag = np.diag(vi_var_new)
            self.vi_var[:,:self.P] = self.vi_var_p_diag 
            
            if update_mu:
                vi_mu_new = np.zeros(shape=(self.N, self.P))
                for m in range(self.M):
                    resid = self.view_node[m].data - np.dot(self.w_node[m].E_w, self.E_z.T).T
                    partial_resid = (resid + np.dot(self.w_node[m].E_w[:,:self.P], self.E_z[:,:self.P].T).T)

                    vi_mu_new_tmp = np.dot(partial_resid, (self.w_node[m].E_w[:,:self.P].T*E_tau_md[m]).T)
                    vi_mu_new_tmp = np.nan_to_num(vi_mu_new_tmp, nan=0.0)

                    vi_mu_new += vi_mu_new_tmp
                y_tmp = 1*self.y_node.y
                y_tmp[np.isnan(y_tmp)] = 0
                vi_mu_new += np.dot(np.dot(self.beta.T_inv.T, self.beta.Sigma_beta_inv), (y_tmp*self.beta.beta+self.beta.beta_zero).T).T
                vi_mu_new = np.dot(vi_mu_new, vi_var_new)

                self.vi_mu[:,:self.P] = vi_mu_new

    def _update_k(self, k, update_mu=True):

        vi_mu_new = np.zeros(self.N)
        vi_var_new = np.zeros(self.N)

        for m in range(self.M):

            # VI var
            vi_var_new += np.ma.dot(self.tau_node[m].E_tau, self.w_node[m].E_w_squared[:,k])

            # VI mu
            resid = self.view_node[m].data - np.dot(self.w_node[m].E_w, self.E_z.T).T
            partial_resid = (resid + np.outer(self.w_node[m].E_w[:,k], self.E_z[:,k]).T)
            
            vi_mu_new += np.ma.sum(self.tau_node[m].E_tau*self.w_node[m].E_w[:,k]*partial_resid, axis=1)


        # VI var:
        # prior variance of Z equals 1
        vi_var_new = 1/(vi_var_new + 1)
        #vi_var_new = vi_var_new*np.ones(self.N)

        # VI mu
        vi_mu_new = vi_mu_new * vi_var_new

        # update mu, var and other internal params
        if update_mu:
            self.vi_mu[:,k] = vi_mu_new
        self.vi_var[:,k] = vi_var_new
        #self.update_params() 04.01 comment

    def update_params(self):

        self.E_z = self.vi_mu
        # self.E_z_squared = self.vi_var + self.vi_mu**2
        self.E_z_squared = np.hstack((np.outer(np.ones(self.N), self.vi_var_p_diag), self.vi_var[:,self.P:])) + self.vi_mu**2
    
    def ELBO(self):

        elbo = 0.0

        # ---- informed block ----
        if self.P > 0:
            Sigma_iZ_inv = self.beta.Sigma_beta_inv
            # log|Sigma_iZ|  via slogdet of its inverse
            _, log_det_inv = np.linalg.slogdet(Sigma_iZ_inv)
            log_det_prior = -log_det_inv                            # = log|Sigma_iZ|
            _, log_det_post = np.linalg.slogdet(self.vi_var_p)

            y_clean = np.nan_to_num(self.y_node.y, nan=0.0)
            prior_mean = (y_clean * self.beta.beta
                          + self.beta.beta_zero)
            diff = self.vi_mu[:, :self.P] - prior_mean

            quad = float(np.einsum('ni,ij,nj->', diff, Sigma_iZ_inv, diff))
            trace = self.N * float(np.trace(Sigma_iZ_inv @ self.vi_var_p))

            # E_q[log p] = -N/2 log|Sigma_iZ| - 1/2 (quad + trace)
            # E_q[log q] = -N/2 log|Sigma^(z)|         (entropy, constant in 2pi e dropped)
            elbo += -0.5 * self.N * log_det_prior
            elbo += -0.5 * (quad + trace)
            elbo += 0.5 * self.N * log_det_post
            elbo += 0.5 * self.N * self.P  # leftover entropy minus prior constant

        # ---- non-informed block ----
        if self.K > self.P:
            sum_Ez2 = float(np.sum(self.E_z_squared[:, self.P:]))
            sum_logvar = float(np.sum(log_eps(self.vi_var[:, self.P:])))
            elbo += -0.5 * sum_Ez2
            elbo += 0.5 * sum_logvar
            elbo += 0.5 * self.N * (self.K - self.P)

        self.elbo = elbo

        # self.elbo = self.N*self.K/2 - np.sum(self.E_z_squared)/2 + np.sum(log_eps(self.vi_var))/2



class nodeFA_hat_w_m(nodeFA_general):
    """
    Class to update variational params of W_hat node (sparsity: ARD) (d times k, for one m)
    """
    def __init__(self, vi_mu, vi_var, m, general_params):
        super().__init__(**general_params)

        self.m = m

        self.vi_mu = vi_mu
        self.vi_var = vi_var

    def MB(self):
        pass

    def update_k(self, k, nominator, denominator, update_mu=True):
        if update_mu:
            self.vi_mu[:,k] = nominator/denominator
        self.vi_var[:,k] = 1/denominator



class nodeFA_w_m(nodeFA_general):  
    """
    Class to define W node (d times k, for one m)
    Gathers together the nodes specifying sparsity structure e.g. W_hat and S or W_tilde and P (TBD)
    """
    def __init__(self, m, general_params):
        super().__init__(**general_params)

        self.E_w = np.zeros((self.D[m], self.K))
        self.E_w_squared = np.ones((self.D[m], self.K))

        self.m = m

        self.E_w_z = np.zeros((self.N, self.D[m]))
        self.E_w_z_squared = np.zeros((self.N, self.D[m]))

        self.elbo = 0

    def MB(self, z_node, view_m_node, tau_m_node,
           hat_w_m_node=None, alpha_m_node=None):
        
        # regardless of W type 
        self.z_node = z_node
        self.view_m_node = view_m_node
        self.tau_m_node = tau_m_node
        
        # ARD
        self.hat_w_m_node = hat_w_m_node
        self.alpha_m_node = alpha_m_node

        self.update_params() 
        self.update_params_z() 

    def update(self, update_mu=True):

        for k in range(self.K):
            self.update_k(k, update_mu=update_mu)

        self.update_params()

        for k in range(self.K):
            self.alpha_m_node.update_k(k)

        self.update_params_z()


        self.tau_m_node.update_params_w_z()


    def update_k(self, k, update_mu=True):


        nominator_second_term_tmp = np.dot(self.E_w, self.z_node.E_z.T*self.z_node.E_z[:,k]).T
        nominator_second_term = nominator_second_term_tmp - np.outer(self.z_node.E_z[:,k]**2, self.E_w[:,k])
        nominator = np.ma.sum(self.tau_m_node.E_tau*((self.view_m_node.data.T*self.z_node.E_z[:,k]).T - nominator_second_term), axis=0)

        denominator = np.ma.dot(self.z_node.E_z_squared[:,k], self.tau_m_node.E_tau) + self.alpha_m_node.E_alpha[k]

        self.hat_w_m_node.update_k(k, nominator, denominator, update_mu=update_mu)


    def update_params(self):


        self.E_w = self.hat_w_m_node.vi_mu
        self.E_w_squared = self.hat_w_m_node.vi_var + self.hat_w_m_node.vi_mu**2

        self.E_hat_w_squared = self.E_w_squared

    def update_params_z(self):

        self.E_w_z = np.dot(self.E_w, self.z_node.E_z.T).T
        
        # # sum of squares sum_k (E W_kd Z_nk)**2
        # term_tmp = np.dot(self.E_w, self.z_node.E_z.T)
        # first_term = (term_tmp)**2
        # # sum oif second moments sum_k (E W_kd**2 Z_nk**2)
        # second_term = np.dot(self.E_w_squared, self.z_node.E_z_squared.T)
        # # sum of squares (just the k=k' cases) sum_k (E W_kd Z_nk)**2
        # third_term = np.dot(self.E_w**2, self.z_node.E_z.T**2)
        # self.E_w_z_squared = (first_term + second_term - third_term).T

        # self.E_w_z_squared = np.zeros((self.N, self.D[self.m]))
        # for n in range(self.N):
        #     for d in range(self.D[self.m]):
        #         Eww = np.outer(self.E_w[d, :], self.E_w[d, :]) + np.diag(self.E_w_squared[d,:] - self.E_w[d,:]**2)
        #         cov_z = 1.0*np.diag(self.z_node.vi_var[n,:])
        #         cov_z[:self.iK, :self.iK] = self.z_node.vi_var_i
        #         Ezz = np.outer(self.z_node.E_z[n, :], self.z_node.E_z[n, :]) + cov_z
        #         self.E_w_z_squared[n, d] = np.sum(Eww*Ezz)

        N = self.N
        D = self.D[self.m]
        K = self.E_w.shape[1]

        # --------------------------------------------------------
        # 1) Build Eww[d] = outer(w_d, w_d) + diag(E_w_sq - E_w^2)
        #    Shape: (D, K, K)
        # --------------------------------------------------------
        diag_w = np.zeros((D, K, K))
        idx = np.arange(K)
        diag_w[:, idx, idx] = self.E_w_squared[:] - self.E_w[:]**2    # (D,K,K)

        Eww = (
            self.E_w[:, :, None] * self.E_w[:, None, :]    # outer products (D,K,K)
            + diag_w
        )                                                  # (D,K,K)


        # --------------------------------------------------------
        # 2) Build cov_z[n] per sample
        #    Base is diag(vi_var[n])
        #    Then override [:iK, :iK]
        #    Shape: (N, K, K)
        # --------------------------------------------------------
        cov_z = np.zeros((N, K, K))
        idx = np.arange(K)
        cov_z[:, idx, idx] = self.z_node.vi_var           # diag per n
        cov_z[:, :self.P, :self.P] = self.z_node.vi_var_p  # block override


        # --------------------------------------------------------
        # 3) Build outer(E_z[n], E_z[n])
        #    Shape: (N, K, K)
        # --------------------------------------------------------
        outer_Ez = self.z_node.E_z[:, :, None] * self.z_node.E_z[:, None, :]


        # --------------------------------------------------------
        # 4) Combine → Ezz[n] = outer(E_z[n]) + cov_z[n]
        #    Shape: (N, K, K)
        # --------------------------------------------------------
        Ezz = outer_Ez + cov_z


        # --------------------------------------------------------
        # 5) Final result: Frobenius inner product for all n,d
        #    tensordot over axes (i,j) = ([1,2],[1,2])
        #    Output shape: (N, D)
        # --------------------------------------------------------
        self.E_w_z_squared = np.tensordot(Ezz, Eww, axes=([1,2], [1,2]))


    def ELBO(self):

        elbo = self.D[self.m]*self.K/2 + self.D[self.m]*np.sum(self.alpha_m_node.E_log_alpha)/2 \
            - np.sum(self.alpha_m_node.E_alpha*self.E_w_squared)/2 + np.sum(log_eps(self.hat_w_m_node.vi_var))/2

        self.elbo = elbo


class nodeFA_alpha_m(nodeFA_general):
    """
    Class to define alpha node (k, for one m)
    """
    def __init__(self, a0, b0, m, general_params):
        super().__init__(**general_params)

        self.m = m    

        self.a0 = a0
        self.b0 = b0

        # start from E_alpha = 1
        # update of vi_a:
        self.vi_a = a0 + self.D[m]*np.ones(self.K)/2
        self.vi_b = self.vi_a + 0.0

        self.update_all_params()

        self.elbo = 0

    def MB(self, hat_w_m_node, w_m_node):
        self.hat_w_m_node = hat_w_m_node
        self.w_m_node = w_m_node


    def update_k(self, k):

        self.vi_b[k] = self.b0 + np.nansum(self.w_m_node.E_hat_w_squared[:,k])/2
        
        # alpha small -> w_hat big TBD - check
        if self.vi_a[k]/self.vi_b[k] < EPS:
            self.vi_b[k] = self.vi_a[k]/EPS
        # alpha big -> w_hat small and potentially not significant
        if self.vi_b[k]/(self.vi_a[k] - 1) < EPS:
            self.vi_b[k] = (self.vi_a[k] - 1)*EPS

        self.update_params()


    def update_params(self):
        self.E_alpha = self.vi_a/self.vi_b
        self.E_inv_alpha = self.vi_b/(self.vi_a - 1)
        self.E_log_alpha = -log_eps(self.vi_b) + self.digamma_vi_a

    def update_all_params(self):
        # including params that are const.
        self.log_gamma_a0 = gammaln(self.a0)
        self.log_gamma_vi_a = gammaln(self.vi_a)
        self.digamma_vi_a = digamma(self.vi_a)

        self.update_params()

        self.kl_const = -self.K*(self.log_gamma_a0) + self.K*(self.a0*log_eps(self.b0))
        self.entropy_const = np.sum(self.vi_a) + np.sum(self.log_gamma_vi_a) + np.sum((1 - self.vi_a)*self.digamma_vi_a)

    def ELBO(self):
        kl = self.kl_const + (self.a0 - 1)*np.sum(self.E_log_alpha) - self.b0*np.sum(self.E_alpha)
        entropy = self.entropy_const - np.sum(log_eps(self.vi_b))
        self.elbo = kl + entropy



class nodeFA_tau_m(nodeFA_general):
    """
    Class to define tau node (dim d, for one m)
    """
    def __init__(self, a0, b0, m, general_params):
        super().__init__(**general_params)

        self.m = m

        self.a0 = a0
        self.b0 = b0

        self.E_resid_squared_half = 0

        self.elbo = 0

    def MB(self, view_m_node, w_m_node, z_node):
        self.w_m_node = w_m_node
        self.view_m_node = view_m_node
        self.z_node = z_node

        # we need MB for this, so it is here and not in init
        self.vi_a = self.a0 + (self.N - np.sum(self.view_m_node.data.mask, axis=0))/2
        self.vi_b = self.vi_a + 0.0
        self.update_all_params()
        self.update_params()
            

    def update(self):
        self.update_params_w_z()
        self.vi_b = self.b0 + np.ma.sum(self.E_resid_squared_half, axis=0)

        self.update_params()
    
    def update_all_params(self):
        self.log_gamma_a0 = gammaln(self.a0)
        self.log_gamma_vi_a = gammaln(self.vi_a)
        self.digamma_vi_a = digamma(self.vi_a)

        # self.update_params()

        self.kl_const = -self.D[self.m]*(self.log_gamma_a0) + self.D[self.m]*(self.a0*log_eps(self.b0))
        self.entropy_cons = np.sum(self.vi_a) + np.sum(self.log_gamma_vi_a) + np.sum((1 - self.vi_a)*self.digamma_vi_a)
    
    def update_params(self):

        self.E_tau_1D = self.vi_a/self.vi_b
        self.E_tau = np.ma.array(np.outer(np.ones(self.N), self.E_tau_1D), mask=self.view_m_node.data.mask)

        self.E_log_tau_1D = -log_eps(self.vi_b) + self.digamma_vi_a
        self.E_log_tau = np.ma.array(np.outer(np.ones(self.N), self.E_log_tau_1D), mask=self.view_m_node.data.mask)

    def update_params_w_z(self):
        # d x n, sum over n

        # <(y_nd - \sum_k z_nk w_kd)**2>/2
        third_term_of_tau = np.ma.array(self.w_m_node.E_w_z_squared, mask=self.view_m_node.data.mask)/2
        first_term_of_tau = self.view_m_node.data**2/2
        second_term_of_tau = - self.view_m_node.data*self.w_m_node.E_w_z

        self.E_resid_squared_half = first_term_of_tau + second_term_of_tau + third_term_of_tau
    
    def ELBO(self):
        kl = self.kl_const + (self.a0 - 1)*np.sum(self.E_log_tau_1D) - self.b0*np.sum(self.E_tau_1D)
        entropy = self.entropy_cons - np.sum(log_eps(self.vi_b))
        self.elbo = kl + entropy


class nodeFA_view_m(nodeFA_general):
    def __init__(self, data_n, m, general_params):
        super().__init__(**general_params)

        self.m = m

        # there is no difference between data and data_original for likelihood == "normal"
        # however, for likelihood == 'Bernoulli", data_original is 0/1 and data is an approximation used for updates
        self.data = data_n
        self.data_original = data_n

        self.elbo = 0

    def MB(self, w_m_node, tau_m_node):

        self.w_m_node = w_m_node
        self.tau_m_node = tau_m_node

    def ELBO(self):
        elbo = -(self.N*self.D[self.m] - np.sum(self.data.mask))*log_eps(2*np.pi)/2 + np.ma.sum(self.tau_m_node.E_log_tau)/2 \
             - np.ma.sum(self.tau_m_node.E_tau*self.tau_m_node.E_resid_squared_half)
        self.elbo = elbo


def starting_params_z(starting_params, N, K):

    if 'z_mu' in starting_params.keys():
        z_mean = 1*starting_params['z_mu']
    else:
        z_mean = np.random.normal(size=(N, K))

    if 'z_var' in starting_params.keys():
        z_var = starting_params['z_var']
    else:
        z_var = np.ones((N, K))

    return z_mean, z_var


def starting_params_hat_w_m(starting_params, key_M, D, K):
    starting_params_m = starting_params[key_M]

    if 'w_mu' in starting_params_m.keys():
        w_mean = 1*starting_params_m['w_mu']
    else:
        w_mean = np.random.normal(size=(D, K))

    if 'w_var' in starting_params_m.keys():
        w_var = 1*starting_params_m['w_var']
    else:
        w_var = np.ones((D, K))

    return w_mean, w_var


def starting_params_s_m(starting_params, key_M, D, K):
    starting_params_m = starting_params[key_M]

    if 's_lambda' in starting_params_m.keys():
        s_lambda = 1.0*starting_params_m['s_lambda']
    else:
        # start with p(s=1) > 0.999
        s_lambda = 10.0*np.ones((D, K))

    return s_lambda


class FA():
    """
    Class to define Factor Analysis model.
    """
    def __init__(self, data, 
                 N, M, K, D, 
                 P=0, Y=None, 
                 starting_params=None, *args, **kwargs):
        
        self.N = N  # number of observations (samples)
        self.M = M  # number of views
        self.K = K  # number of hidden factors
        self.D = D  # a list containing number of features in each view
        self.P = P

        general_params = {'N': self.N, 'K': self.K, 'P': self.P, 'D': self.D, 'M': self.M}

        # starting options
        if starting_params is None:
            starting_params = dict()
        for m in range(M):
            if not 'M'+str(m) in starting_params.keys():
                starting_params.update({'M'+str(m): dict()})
        if 'centering_data' in starting_params.keys():
            center_data = starting_params['centering_data']
        else:
            center_data = [True for m in range(M)]       

        # CREATING NODES:
        self.node_y = nodeFA_y(y=Y, general_params=general_params)

        self.node_beta=nodeFA_beta(general_params=general_params)

        z_mean, z_var = starting_params_z(starting_params, self.N, self.K)
        self.node_z = nodeFA_z(vi_mu=z_mean, vi_var=z_var, general_params=general_params)

        self.nodelist_view = []

        self.nodelist_w_not_sparse = []

        self.nodelist_hat_w = []
        self.nodelist_alpha = []

        self.nodelist_w = []

        
        self.nodelist_tau = []

        for m in range(self.M):
            key_tmp = 'M'+str(m)
            data_m = data[key_tmp]


            data_m = np.array(data_m)
            data_m = np.ma.array(data_m, mask=np.isnan(data_m))
            feature_mean_m = np.ma.mean(data_m, axis=0)
            node_view_m = nodeFA_view_m(data_m - feature_mean_m, m, general_params=general_params)
            node_view_m.data_mean = feature_mean_m
            self.nodelist_view.append(node_view_m)

            w_mu, w_var = starting_params_hat_w_m(starting_params, key_tmp, D[m], K)
            node_hat_w_m = nodeFA_hat_w_m(w_mu, w_var, m, general_params=general_params) 
            self.nodelist_hat_w.append(node_hat_w_m)
            node_alpha_m = nodeFA_alpha_m(1e-14, 1e-14, m, general_params=general_params)
            self.nodelist_alpha.append(node_alpha_m)

            node_w_m = nodeFA_w_m(m, general_params=general_params)
            self.nodelist_w.append(node_w_m)

            node_tau_m = nodeFA_tau_m(0.001, 0.001, m, general_params=general_params)
            self.nodelist_tau.append(node_tau_m)

        self.elbo = 0

    def MB(self):

        self.node_beta.MB(self.node_y, self.node_z)

        self.node_z.MB(self.nodelist_view, self.nodelist_w, self.nodelist_tau,
                       y=self.node_y, beta=self.node_beta)

        for m in range(self.M):
            self.nodelist_view[m].MB(self.nodelist_w[m], self.nodelist_tau[m])

            self.nodelist_w[m].MB(self.node_z, self.nodelist_view[m], self.nodelist_tau[m],
                                  self.nodelist_hat_w[m], self.nodelist_alpha[m])
            
            self.nodelist_alpha[m].MB(self.nodelist_hat_w[m], self.nodelist_w[m])

            self.nodelist_tau[m].MB(self.nodelist_view[m], self.nodelist_w[m], self.node_z)
       
    def update(self,  update_mu_p=True, update_mu_k=True, update_ind=False):

        self.node_beta.update()

        # update Z
        self.node_z.update(update_mu_p=update_mu_p, update_mu_k=update_mu_k, update_ind=update_ind)

        # update W
        # and all the nodes defying sparsity
        #  - it depends on tau params, but not tau_w_z
        for m in range(self.M):
            self.nodelist_w[m].update()

        # update tau by m
        for m in range(self.M):
            self.nodelist_tau[m].update()


    def ELBO(self):

        # compute elbo
        self.node_z.ELBO()
        for m in range(self.M):
            self.nodelist_w[m].ELBO()
            self.nodelist_alpha[m].ELBO()

            self.nodelist_tau[m].ELBO()
        
            self.nodelist_view[m].ELBO()
            
        # update self.elbo
        elbo = 0
        elbo += self.node_z.elbo
        for m in range(self.M):
            elbo += self.nodelist_w[m].elbo
            elbo += self.nodelist_alpha[m].elbo
            elbo += self.nodelist_tau[m].elbo
            elbo += self.nodelist_view[m].elbo

        self.elbo = elbo

    def get_elbo(self):
        return self.elbo
    
    
    def variance_explained_per_factor(self):

        var_exp_nominator = np.zeros(self.K)
        var_exp_denominator = np.zeros(self.K)

        for k in range(self.K):
            for m in range(self.M):
                var_exp_nominator[k] += np.ma.sum((self.nodelist_view[m].data - np.outer(self.node_z.E_z[:,k], self.nodelist_w[m].E_w[:,k]))**2)
                var_exp_denominator[k] += np.ma.sum(self.nodelist_view[m].data**2)
        
        return 1 - var_exp_nominator/var_exp_denominator

    def variance_explained_per_view(self):

        var_exp_nominator = np.zeros(self.M)
        var_exp_denominator = np.zeros(self.M)

        for m in range(self.M):
            var_exp_nominator[m] += np.ma.sum((self.nodelist_view[m].data - np.dot(self.node_z.E_z, self.nodelist_w[m].E_w.T))**2)
            var_exp_denominator[m] += np.ma.sum(self.nodelist_view[m].data**2)
        
        return 1 - var_exp_nominator/var_exp_denominator
    
    def variance_explained_per_factor_view(self):

        var_exp_nominator = np.zeros((self.K, self.M))
        var_exp_denominator = np.zeros((self.K, self.M))

        for k in range(self.K):
            for m in range(self.M):
                var_exp_nominator[k, m] = np.ma.sum((self.nodelist_view[m].data - np.outer(self.node_z.E_z[:,k], self.nodelist_w[m].E_w[:,k]))**2)
                var_exp_denominator[k, m] = np.ma.sum(self.nodelist_view[m].data**2)
        
        return 1 - var_exp_nominator/var_exp_denominator