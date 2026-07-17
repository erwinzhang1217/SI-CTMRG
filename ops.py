r"""classes of linear algebra operations"""

import torch
import numpy as np
from utils import vprint


# QR decomposition with gauge fixing for uniqueness
class QR(torch.autograd.Function):
    def forward(self, A):
        Q, R = torch.qr(A)
        #using gauge fixing from uniqueness of QR thin matrix with diag R>0
        # Make diagonal of R positive
        # Sort diag(R) by absolute value in descending order
        
        #diag = torch.diagonal(R)
        #abs_diag, indices = torch.sort(torch.abs(diag), descending=True)

        # Reorder columns of Q and rows/columns of R
        #Q = Q[:, indices]
        #R = R[indices, :]
        #R = R[:, indices]
        
        # Fix sign of R's diagonal
        
        diag_sorted = torch.diagonal(R)
        sign = torch.sign(diag_sorted)
        sign[sign == 0] = 1  # Avoid zero sign ambiguity
        #print("sign:", sign)
        # Reshape for proper broadcasting
        Q = Q * sign.unsqueeze(0)      # multiply columns of Q
        R = R * sign.unsqueeze(1)      # multiply rows of R
        #R = R * sign.unsqueeze(0)      # multiply columns of R
        
        self.save_for_backward(Q, R)



        return Q, R
    
    def backward(self, dQ, dR):
        #backward pass for QR decomposition
        #threshold = 1e-12
        Q, R = self.saved_tensors
        #R[torch.abs(R) < threshold] = 0
        M = R@dR.t()-dQ.t()@Q
        copyltuM = torch.tril(M) + torch.tril(M,-1).t()
        #R[torch.abs(R) < threshold] = 0
    
        #R_inv = torch.inverse(R)
        #dA  = (dQ + Q@copyltuM)@R_inv.t()
        #use triangular solver instead
        #add small perturbing term on R to avoid divergence
        e = 1e-5
        e = e*torch.eye(R.size(0), dtype=R.dtype, device=R.device)
        #print("R at device:",R.device)

        N = (dQ+Q@copyltuM).t()

        X = torch.triangular_solve(N, R+e ,upper=True)
        dA = X.solution.t()
        return dA


#eigenvalue decomposition of symmetric matrix
class SYMEIG(torch.autograd.Function):
    @staticmethod
    def forward(self, A):
        r"""
        :param A: square symmetric matrix
        :type A: torch.Tensor
        :return: eigenvalues values D, eigenvectors vectors U
        :rtype: torch.Tensor, torch.Tensor

        Computes symmetric decomposition :math:`M= UDU^\dagger`.
        """
        # is input validation (A is square and symmetric) provided by torch.linalg.eigh ?

        D, U = torch.linalg.eigh(A)
        # torch.symeig returns eigenpairs ordered in the ascending order with 
        # respect to eigenvalues. Reorder the eigenpairs by abs value of the eigenvalues
        # abs(D)
        absD,p= torch.sort(torch.abs(D),descending=True)
        D= D[p]
        U= U[:,p]

        self.save_for_backward(D,U)
        return D,U

    @staticmethod
    def backward(self, dD, dU):
        r"""
        :param dD: gradient on D
        :type dD: torch.Tensor
        :param dU: gradient on U
        :type dU: torch.Tensor
        :return: gradient
        :rtype: torch.Tensor

        Computes backward gradient for ED of symmetric matrix with regularization
        of :math:`F_{ij}=1/(D_i - D_j)`
        """
        epsilon=1.0e-12
        D, U= self.saved_tensors
        Uh = U.t().conj()
        D_scale= D[0].abs() # D is ordered in descending fashion by abs val

        F = (D - D[:, None])
        F = F/(F**2 + epsilon)
        F.diagonal().fill_(0)
        
        dA = U @ (torch.diag(dD) + F*(Uh@dU)) @ Uh
        return dA


def svd_block_backward(dU, dS, dV, U, S, V):
    #U, S, V = self.saved_tensors
    Vt = V.t()
    Ut = U.t()
    M = U.size(0)
    N = V.size(0)
    NS = len(S)

    F = (S - S[:, None])
    F = __safe_inverse(F)
    F.diagonal().fill_(0)

    G = (S + S[:, None])
    G.diagonal().fill_(np.inf)
    G = 1/G

    UdU = Ut @ dU
    VdV = Vt @ dV

    Su = (F+G)*(UdU-UdU.t())/2
    Sv = (F-G)*(VdV-VdV.t())/2

    dA = U @ (Su + Sv + torch.diag(dS)) @ Vt
    if (M>NS):
        dA = dA + (torch.eye(M, dtype=dU.dtype, device=dU.device) - U@Ut) @ (dU/S) @ Vt
    if (N>NS):
        dA = dA + (U/S) @ dV.t() @ (torch.eye(N, dtype=dU.dtype, device=dU.device) - V@Vt)
    #print("backward using block svd")
    return dA

def __safe_inverse(x, epsilon=None):
    """ Elementwise inverse with optional (if epsilon is not None) protection against 
        infinite values (division by zero)
    """
    safe_inv_epsilon = 1e-5
    if epsilon is None:
        epsilon = safe_inv_epsilon
    if epsilon == 0:
        return 1/x
    else:
        return x/(x**2 + epsilon)

def expand_to(T1, T2):
    if T1.shape[1] < T2.shape[1]:
        new_T = torch.zeros_like(T2)
        new_T[:T1.shape[0],:T1.shape[1]] = T1
        return new_T
    else:
        return T1

class SVD(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, k):
        U, s, V =torch.linalg.svd(A, full_matrices=False)
        U_trunc = U[:, :k]
        s_trunc = s[:k]
        V_trunc = V[:k, :].t()

        ctx.save_for_backward( U, s, V.t())
        ctx.k = k

        return U_trunc, s_trunc, V_trunc
    '''
    @staticmethod
    def backward(ctx: F.Any, *grad_outputs: F.Any) -> F.Any:
        return super().backward(ctx, *grad_outputs)
    '''
    @staticmethod
    def backward(ctx, dU, dS, dV):
        U, S, V = ctx.saved_tensors
        # Ensure that dU, dS, dV have the same shape as U, S, V
        if dU.shape != U.shape:
            dU = expand_to(dU, U)
        if dS.shape != S.shape:
            # Ensure dS is a vector of the same length as S fill with zeros if necessary
            dS_new = torch.zeros_like(S)
            dS_new[:len(dS)] = dS
            dS = dS_new

        if dV.shape != V.shape:
            dV = expand_to(dV, V)
        dA = svd_block_backward(dU, dS, dV, U, S, V)

        #print("backward using svd with norm:", dA.norm().item())


        return dA,None


@torch.no_grad()
def svd_flip_torch(U, Vh, u_based_decision=True):
    if u_based_decision:
        idx = torch.argmax(U.abs(), dim=0)
        signs = torch.sign(U.gather(0, idx.unsqueeze(0)).squeeze(0))
    else:
        idx = torch.argmax(Vh.abs(), dim=1)
        signs = torch.sign(Vh.gather(1, idx.unsqueeze(1)).squeeze(1))
    signs[signs == 0] = 1.0
    U *= signs
    Vh *= signs.unsqueeze(1)
    return U, Vh

class SVD_sign_flipped(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, k):
        # CUDA can use cuSOLVER driver selection; CPU must call without `driver`.
        if A.is_cuda:
            U, s, V = torch.linalg.svd(A, full_matrices=False, driver="gesvdj")
        else:
            U, s, V = torch.linalg.svd(A, full_matrices=False)
        U_trunc = U[:, :k]
        s_trunc = s[:k]
        V_trunc = V[:k, :].t()

        U_trunc, Vh_trunc = svd_flip_torch(U_trunc, V_trunc.t(), u_based_decision=True)
        V_trunc = Vh_trunc.t()
        

        ctx.save_for_backward( U, s, V.t())
        ctx.k = k

        return U_trunc, s_trunc, V_trunc
    '''
    @staticmethod
    def backward(ctx: F.Any, *grad_outputs: F.Any) -> F.Any:
        return super().backward(ctx, *grad_outputs)
    '''
    @staticmethod
    def backward(ctx, dU, dS, dV):
        U, S, V = ctx.saved_tensors
        # Ensure that dU, dS, dV have the same shape as U, S, V
        if dU.shape != U.shape:
            dU = expand_to(dU, U)
        if dS.shape != S.shape:
            # Ensure dS is a vector of the same length as S fill with zeros if necessary
            dS_new = torch.zeros_like(S)
            dS_new[:len(dS)] = dS
            dS = dS_new

        if dV.shape != V.shape:
            dV = expand_to(dV, V)
        dA = svd_block_backward(dU, dS, dV, U, S, V)

        #print("backward using svd with norm:", dA.norm().item())


        return dA,None

# fixed point equation for backward pass of CTMRG
def a_grad_fxpt(a, C_fxpt, T_fxpt,C,T,deda,a0, n_iter=30):
    """
    Apply the implicit function theorem to compute the gradient of the fixed point iteration
    with respect to the input tensor a.
    Args:
        a (torch.Tensor): Input tensor for which the gradient is computed.
        C_fxpt (torch.Tensor): Fixed point tensor C.
        T_fxpt (torch.Tensor): Fixed point tensor T.
        C (torch.Tensor): Current tensor C from the CTM iteration.
        T (torch.Tensor): Current tensor T from the CTM iteration.
        n_iter (int): Number of iterations for the fixed point iteration.
    Returns:
        a_grad_inputs (tuple): Gradients of C_fxpt and T_fxpt with respect to a.
    """    
    #apply implicit function theorem for the gradient of de/da for the fixed point iteration
    import time
    #grad_Crecycle = grad_inputs[0] # ∂ctm/∂Crecycle
    #grad_Trecycle = grad_inputs[1]  # ∂ctm/∂Trecycle
    n_iter = 30  # Number of maximum iterations for the fixed point iteration

    #time the fixed point iteration
    start = time.time()


    C_fxpt_grad_0 = C_fxpt.grad.clone().detach()  # Clone to avoid modifying original gradients
    T_fxpt_grad_0 = T_fxpt.grad.clone().detach()  # Clone to avoid modifying original gradients

    # Initialize gradients for the fixed point iteration
    #copy gradients from the backward pass of C_fxpt and T_fxpt
    grad_inputs = (C_fxpt_grad_0, T_fxpt_grad_0)  # Initialize gradients from the backward pass

    #grad_inputs = (C_fxpt.grad, T_fxpt.grad)  # Initialize gradients

    # Calculate the gradient of (C_fxpt, T_fxpt) with respect to (a,) for the implicit function theorem
    #a_grad_inputs = torch.autograd.grad(outputs=(C_fxpt, T_fxpt), inputs=(a,), retain_graph=True)

    #sum terms of the gradients of C_fxpt, T_fxpt
    grad_sum = (grad_inputs[0], grad_inputs[1])


    for i in range(n_iter):

        grad_inputs_prev = grad_inputs  # Store previous gradients for convergence check
        
        grad_inputs = torch.autograd.grad(
        outputs=(C_fxpt, T_fxpt),
        inputs=(C,T),
        grad_outputs=(grad_inputs[0], grad_inputs[1]),
        retain_graph=True,
        ) # this is de/da via implicit path

        #print("the norm of grad_inputs[0] at iteration", i, ":", grad_inputs[0].norm().item(),"max:", grad_inputs[0].max().item())

        #stop if the gradient is not stricly decreasing
        if torch.norm(grad_inputs[0]) > torch.norm(grad_inputs_prev[0]) or torch.norm(grad_inputs[1]) > torch.norm(grad_inputs_prev[1]):
            vprint("Stopping fixed point iteration at iteration", i, "due to non-decreasing gradient.")
            break
        
        #sum up the gradients of C_fxpt and T_fxpt
        grad_sum = (grad_sum[0] + grad_inputs[0], grad_sum[1] + grad_inputs[1])
        

    # multiply with a_grad_inputs to get the gradient of the fixed point iteration
    a_grad_inputs = torch.autograd.grad(outputs=(C_fxpt, T_fxpt),inputs=(a,), retain_graph=True, grad_outputs=(grad_sum[0], grad_sum[1]))
    #a0_grad = torch.autograd.grad(outputs=(a,), inputs=(a0,), retain_graph=True, grad_outputs=(a_grad_inputs[0],))[0]  # Compute the gradient of a with respect to itself
    vprint("the norm of a_grad_inputs[0] after iteration", i, ":", a_grad_inputs[0].norm().item(),"max:", a_grad_inputs[0].max().item())

    #gradient contribution from make_c4v_symm_A1
    a0_grad = torch.autograd.grad(outputs=(a,), inputs=(a0,), retain_graph=True, grad_outputs=(a_grad_inputs[0]+deda,))[0]  # Compute the gradient of a with respect to itself


    end = time.time()

    vprint("Time for fixed point iteration:", end - start)
    #print("Final grad of Crecycle:", grad_inputs[0])

    return a0_grad

# fixed point equation for backward pass of CTMRG (for generic case on GPU)
def a_grad_fxpt_GPU(a, Cs_fxpt, Ts_fxpt,Cs,Ts, grad_0,a0, n_iter=30, use_diag_refl_sym=False):
    """
    Apply the implicit function theorem to compute the gradient of the fixed point iteration
    with respect to the input tensor a.

    When *use_diag_refl_sym* is True the NE diagonal reflection symmetry is
    exploited: only the 5 independent environment tensors (C1, C2, C4, T1, T4)
    are passed as ``inputs`` to ``torch.autograd.grad``.  The dependent tensors
    C3 = C1^T, T2 = T1.permute(1,0,2,3), T3 = T4.permute(1,0,2,3) are views
    of their independent counterparts, so their gradient paths are captured
    automatically.  The 5-component VJP result is expanded back to 8 components
    via the symmetry relations for the next Neumann-series iteration.
    """
    import time
    start = time.time()

    deda = grad_0[0]
    vprint("the norm of deda at start:", deda.norm().item(),"max:", deda.max().item())

    grad_inputs_C = tuple(g.detach() for g in grad_0[1:5])
    grad_inputs_T = tuple(g.detach() for g in grad_0[5:9])

    if use_diag_refl_sym:
        Cs_indep  = [Cs[0], Cs[1], Cs[3]]           # C1, C2, C4
        Ts_indep  = [Ts[0], Ts[3]]                   # T1, T4
        n_Ci, n_Ti = len(Cs_indep), len(Ts_indep)

        def _fold_grad(gC, gT):
            """Fold dependent grad-outputs into independent ones."""
            gC1 = gC[0] + gC[2].T                        # C3_fxpt = C1_fxpt^T
            gC2 = gC[1]
            gC4 = gC[3]
            gT1 = gT[0] + gT[1].permute(1, 0, 2, 3)     # T2_fxpt = T1_fxpt.perm
            gT4 = gT[3] + gT[2].permute(1, 0, 2, 3)     # T3_fxpt = T4_fxpt.perm
            return (gC1, gC2, gC4), (gT1, gT4)

        def _expand_grad(gCi, gTi):
            """Expand 5 independent gradients back to full 8-component vectors."""
            gC = (gCi[0], gCi[1], gCi[0].T, gCi[2])     # C3 = C1^T
            gT = (gTi[0], gTi[0].permute(1, 0, 2, 3),   # T2 = T1.perm
                  gTi[1].permute(1, 0, 2, 3), gTi[1])    # T3 = T4.perm
            return gC, gT

        grad_Ci, grad_Ti = _fold_grad(grad_inputs_C, grad_inputs_T)
        grad_sum = ((grad_Ci, grad_Ti))

        for i in range(n_iter):
            grad_prev = [*grad_Ci, *grad_Ti]

            full_gC, full_gT = _expand_grad(grad_Ci, grad_Ti)

            grad_inputs = torch.autograd.grad(
                outputs=(*Cs_fxpt, *Ts_fxpt),
                inputs=(*Cs_indep, *Ts_indep),
                grad_outputs=(*full_gC, *full_gT),
                retain_graph=True,
            )

            grad_Ci = tuple(g.detach() for g in grad_inputs[:n_Ci])
            grad_Ti = tuple(g.detach() for g in grad_inputs[n_Ci:])

            grad_C_decreasing = all(
                torch.norm(grad_Ci[j]) <= torch.norm(grad_prev[j])
                for j in range(n_Ci))
            grad_T_decreasing = all(
                torch.norm(grad_Ti[j]) <= torch.norm(grad_prev[n_Ci + j])
                for j in range(n_Ti))

            vprint(f"grad_Cs_norms at iteration {i}:",
                  [grad_Ci[j].norm().item() for j in range(n_Ci)])
            vprint(f"grad_Ts_norms at iteration {i}:",
                  [grad_Ti[j].norm().item() for j in range(n_Ti)])

            with torch.no_grad():
                grad_sum_Ci = tuple(grad_sum[0][j] + grad_Ci[j] for j in range(n_Ci))
                grad_sum_Ti = tuple(grad_sum[1][j] + grad_Ti[j] for j in range(n_Ti))
                grad_sum = (grad_sum_Ci, grad_sum_Ti)

            if not grad_C_decreasing or not grad_T_decreasing:
                print("Stopping fixed point iteration at iteration", i,
                      "due to non-decreasing gradient.")
                break

        grad_sum_Ci, grad_sum_Ti = grad_sum
        vprint(f"grad norms for C and T after fixed point iteration:",
              [g.norm().item() for g in grad_sum_Ci],
              [g.norm().item() for g in grad_sum_Ti])

        full_gC_sum, full_gT_sum = _expand_grad(grad_sum_Ci, grad_sum_Ti)
        a_grad_inputs = torch.autograd.grad(
            outputs=(*Cs_fxpt, *Ts_fxpt), inputs=(a,),
            retain_graph=False,
            grad_outputs=(*full_gC_sum, *full_gT_sum))

    else:
        grad_sum = (grad_inputs_C, grad_inputs_T)

        for i in range(n_iter):

            grad_inputs_prev =[*grad_inputs_C, *grad_inputs_T]
            
            grad_inputs = torch.autograd.grad(
            outputs=(*Cs_fxpt, *Ts_fxpt),
            inputs=(*Cs,*Ts),
            grad_outputs=(*grad_inputs_C, *grad_inputs_T),
            retain_graph=True,
            )

            n_C = len(Cs)
            grad_inputs_C = grad_inputs[:n_C]
            grad_inputs_T = grad_inputs[n_C:]

            grad_inputs_C = tuple(g.detach() for g in grad_inputs_C)
            grad_inputs_T = tuple(g.detach() for g in grad_inputs_T)

            grad_C_decreasing = all(torch.norm(grad_inputs_C[j]) <= torch.norm(grad_inputs_prev[j]) for j in range(len(grad_inputs_C)))
            grad_T_decreasing = all(torch.norm(grad_inputs_T[j]) <= torch.norm(grad_inputs_prev[j+len(grad_inputs_C)]) for j in range(len(grad_inputs_T)))

            vprint(f"grad_Cs_norms at iteration {i}:", [grad_inputs_C[j].norm().item() for j in range(len(grad_inputs_C))])
            vprint(f"grad_Ts_norms at iteration {i}:", [grad_inputs_T[j].norm().item() for j in range(len(grad_inputs_T))])

            with torch.no_grad():
                grad_sum_C = tuple(grad_sum[0][j] + grad_inputs_C[j] for j in range(len(grad_inputs_C)))
                grad_sum_T = tuple(grad_sum[1][j] + grad_inputs_T[j] for j in range(len(grad_inputs_T)))

                grad_sum = (grad_sum_C, grad_sum_T)

            if not grad_C_decreasing or not grad_T_decreasing:
                vprint("Stopping fixed point iteration at iteration", i, "due to non-decreasing gradient.")
                break

        vprint(f"grad norms for C and T after fixed point iteration:", [g.norm().item() for g in grad_sum_C], [g.norm().item() for g in grad_sum_T])

        a_grad_inputs = torch.autograd.grad(outputs=(*Cs_fxpt, *Ts_fxpt),inputs=(a,), retain_graph=False, grad_outputs=(*grad_sum_C, *grad_sum_T))

    vprint("the norm of a_grad_inputs[0] after iteration", i, ":", a_grad_inputs[0].norm().item(),"max:", a_grad_inputs[0].max().item())

    a0_grad = torch.autograd.grad(outputs=(a,), inputs=(a0,), retain_graph=False, grad_outputs=(a_grad_inputs[0]+deda,))[0]

    end = time.time()
    vprint("Time for fixed point iteration:", end - start)

    return a0_grad



def __safe_inverse(x, epsilon=1e-5):
    return x / (x**2 + epsilon)

def svd_block_backward_batched(dU, dS, dV, U, S, V):
    Vt = V.transpose(-2, -1)
    Ut = U.transpose(-2, -1)
    B, M, _ = U.shape
    _, N, _ = V.shape
    NS = S.size(-1)

    # Compute F and G safely
    S_i = S.unsqueeze(-1)  # (B, k, 1)
    S_j = S.unsqueeze(-2)  # (B, 1, k)

    F_raw = S_i - S_j
    G_raw = S_i + S_j

    eye = torch.eye(NS, dtype=S.dtype, device=S.device).unsqueeze(0)  # (1, k, k)

    F = __safe_inverse(F_raw) * (1 - eye)  # set diagonals to zero
    G = __safe_inverse(G_raw).masked_fill(eye.bool(), 0.0)  # set diagonals to 0 after inf reciprocal

    UdU = torch.matmul(Ut, dU)  # (B, k, k)
    VdV = torch.matmul(Vt, dV)  # (B, k, k)

    Su = (F + G) * (UdU - UdU.transpose(-2, -1)) / 2
    Sv = (F - G) * (VdV - VdV.transpose(-2, -1)) / 2

    dS_diag = torch.diag_embed(dS)
    dA = U @ (Su + Sv + dS_diag) @ Vt

    # Correct for non-square matrices (rank-deficient gradients)
    if M > NS:
        I_M = torch.eye(M, dtype=U.dtype, device=U.device).expand(B, M, M)
        dA += (I_M - U @ Ut) @ ((dU / S.unsqueeze(-2)) @ Vt)
    if N > NS:
        I_N = torch.eye(N, dtype=V.dtype, device=V.device).expand(B, N, N)
        dA += (U / S.unsqueeze(-2)) @ dV.transpose(-2, -1) @ (I_N - V @ Vt)

    return dA

