import numpy as np
from kernelBase import *

class GaussianKernelApproximation:
    """
    Gaussian Kernel Approximation (GKA) for trajectory approximation.
    """

    def __init__(self, traj, t, N_kernels=20, kernel_type="Gaussian"):
        """
        Initialize GKA with a trajectory.
        """

        # Ensure traj is 2D internally: (T, D)
        traj = np.atleast_2d(traj)
        if traj.shape[0] != len(t):
            traj = traj.T

        self.traj = traj
        self.t = t
        self.N_kernels = N_kernels
        self.kernel_type = kernel_type
        self.T_total = t[-1]

        # Create kernel base
        self.kb = kernelBase(N_kernels, self.T_total, kernel_type, 'linear')

        # Regression matrices
        self._compute_regression_matrices()

        # Compute weights
        self.w = self._compute_weights()

        # Detect 1D trajectory and flatten weights
        if self.w.shape[1] == 1:
            self.w = self.w[:, 0]   # flatten to shape (N_kernels,)
            self.is_1d = True
        else:
            self.is_1d = False

    def _compute_regression_matrices(self):
        """Compute Psi and Psi_dot matrices."""
        T = len(self.t)
        self.Psi = np.zeros((T, self.N_kernels))
        self.Psi_dot = np.zeros((T, self.N_kernels))

        for i, ti in enumerate(self.t):
            self.Psi[i, :] = self.kb.get_psi_vals_t(ti)
            self.Psi_dot[i, :] = self.kb.get_dpsi_vals_t(ti)

    def _compute_weights(self):
        """Compute kernel weights."""
        D = self.traj.shape[1]
        w = np.zeros((self.N_kernels, D))
        pinvPsi = np.linalg.pinv(self.Psi)

        for d in range(D):
            w[:, d] = pinvPsi @ self.traj[:, d]

        return w

    def get_approximation(self):
        """Return approximated trajectory and derivative."""
        f_approx = self.Psi @ self.w
        df_approx = self.Psi_dot @ self.w

        # If 1D, return 1D arrays like the old function
        # if self.is_1d:
        #     return f_approx, df_approx

        return f_approx, df_approx

    def get_values(self, t_in):
        """
        Evaluate approximation and derivative at a time t_in.
        """
        psi = self.kb.get_psi_vals_t(t_in)
        psi_dot = self.kb.get_dpsi_vals_t(t_in)

        f = psi @ self.w
        df = psi_dot @ self.w

        return f, df
