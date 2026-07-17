"""Projector construction for CTMRG.

Three methods are exposed (selected via ``ctm.projector_method`` in the config):

* ``projector_svd_faster``           -- standard CTMRG: full truncated SVD (baseline).
* ``projector_nystrom_iter_faster``  -- SI-CTMRG: subspace iteration (QR + small SVD),
                                        the method introduced in the paper.
* ``projector_nystrom_recycle_fast`` -- SI-CTMRG with environment recycling: the
                                        rangefinder subspaces are reused across CTM
                                        steps, avoiding most of the QR work.

The ``nystrom``-prefixed methods are the SI-CTMRG projectors; ``svd`` is the
conventional SVD projector kept for comparison.
"""

import torch
from torch import einsum
from torch.linalg import eigvalsh
from ops import QR, SYMEIG, SVD, SVD_sign_flipped
from sym import rot_90, testc4vsym, vertical_reflection, horizontal_reflection
from utils import vprint
import time
from utils import expand_tensor_zero_padding, SegmentTimer

from generic_obs import observables, observablesJ1J2, observables_unbatched, observables_2x2, observables_tri_Heisenberg
from QRCTM import ctmrg_dl, enlarged_C_QR, enlarged_C_QR2
#from pepsflow.models.ctm import CtmSymmetric, CtmGeneral, CtmMirrorSymmetric

#from pepsflow.models.tensors import Tensors
#from pepsflow.ipeps.ipeps import make_ipeps, iPEPS
import cotengra as ctg

diag = torch.diag
argsort= lambda x: torch.sort(x, dim=- 1, descending=True, stable=False, out=None)[1]
transpose = torch.permute

#device = 'cuda' if torch.cuda.is_available() else 'cpu'
#timer = SegmentTimer(device=device)






def projector_svd_faster(C_n1,C_n2,C_n3,C_n4, chi, Projs_s0=None, Projs_b0=None, p=5, n_iter=0):
    """
    Perform random SVD on the full environment and return the projectors.
    
    Parameters:
        rho_fulls: full environment, shape (4, chi*D*D, chi*D*D)
        chi: bond dimension
    Returns:
        Projs_s: Projectors shape (chi*D*D, chi*D*D) {Pr2,Pd3, Pl4, Pu1}
        Projs_b: Projectors shape (chi*D*D, chi*D*D) {Pr3, Pd4, Pl1, Pu2}
    """ 

    #reshaping the C_ns to shape (4, chi*D*D, chi*D*D)
    C_n1 = C_n1.reshape(C_n1.shape[0]*C_n1.shape[1]*C_n1.shape[2], C_n1.shape[3]*C_n1.shape[4]*C_n1.shape[5])
    C_n2 = C_n2.reshape(C_n2.shape[0]*C_n2.shape[1]*C_n2.shape[2], C_n2.shape[3]*C_n2.shape[4]*C_n2.shape[5])
    C_n3 = C_n3.reshape(C_n3.shape[0]*C_n3.shape[1]*C_n3.shape[2], C_n3.shape[3]*C_n3.shape[4]*C_n3.shape[5])
    C_n4 = C_n4.reshape(C_n4.shape[0]*C_n4.shape[1]*C_n4.shape[2], C_n4.shape[3]*C_n4.shape[4]*C_n4.shape[5])

    #U, S, V = torch.svd_lowrank(rho_fulls, chi)
    rho_fulls = C_n1 @ C_n2 @ C_n3 @ C_n4
    U, S, V = SVD_sign_flipped.apply(rho_fulls, chi)


    #renormalize S
    #S = S / S.abs().amax().item()

    Vh = V.transpose(-2,-1) # transpose V to match the shape of Vh


    #take the sqrt of the inverse of S
    eps = 1e-12
    S_inv_sqrt = torch.diag_embed(1 / torch.sqrt(S.clamp(min=eps)))

    Projs_s =  C_n3 @ (C_n4 @ Vh.transpose(0,1) )@ S_inv_sqrt # s corresponding to connecting to corners with smaller index
    Projs_b = S_inv_sqrt @ U.transpose(0,1) @ C_n1 @ C_n2 # b corresponding to connecting to corners with bigger index

    return Projs_s, Projs_b



    








def projector_nystrom_iter_faster(C_n1,C_n2,C_n3,C_n4, chi, Projs_s0=None, Projs_b0=None, p=None):
    """
    Perform Nystrom method on the full environment and return the projectors.
    iterative process with rho.t@rho to refine the projectors to the top chi subspace
    
    Parameters:
        rho_fulls: full environment, shape (4, chi*D*D, chi*D*D)
        chi: bond dimension
    Returns:
        Projs_s: Projectors shape (4, chi*D*D, chi*D*D) {Pr2,Pd3, Pl4, Pu1}
        Projs_b: Projectors shape (4, chi*D*D, chi*D*D) {Pr3, Pd4, Pl1, Pu2}
    """ 

    #reshaping the C_ns to shape (4, chi*D*D, chi*D*D)
    C_n1 = C_n1.reshape(C_n1.shape[0]*C_n1.shape[1]*C_n1.shape[2], C_n1.shape[3]*C_n1.shape[4]*C_n1.shape[5])
    C_n2 = C_n2.reshape(C_n2.shape[0]*C_n2.shape[1]*C_n2.shape[2], C_n2.shape[3]*C_n2.shape[4]*C_n2.shape[5])
    C_n3 = C_n3.reshape(C_n3.shape[0]*C_n3.shape[1]*C_n3.shape[2], C_n3.shape[3]*C_n3.shape[4]*C_n3.shape[5])
    C_n4 = C_n4.reshape(C_n4.shape[0]*C_n4.shape[1]*C_n4.shape[2], C_n4.shape[3]*C_n4.shape[4]*C_n4.shape[5])


    #create random matrix for Nystrom method
    #start_time = time.time()
    #extra state dimension p
    if Projs_s0 is None and Projs_b0 is None:
        #print("Using random projectors for Nystrom method")
        with torch.no_grad():
            if p is None:
                #p = 10+0*int( 0.5*chi) 
                p = 2*chi  # number of extra random states for Nystrom method
            
            #seed = torch.randint(0, 10000, (1,)).item()  # random seed for reproducibility
            #print(f"Using random seed {seed} for Nystrom method")
            #seed  =4
            #torch.manual_seed(seed)  # for reproducibility
            #X = torch.randn(rho_fulls.shape[1],  chi+p, device=rho_fulls.device, dtype=rho_fulls.dtype)
            X = torch.randn(C_n4.shape[1],  chi+p, device=C_n4.device, dtype=C_n4.dtype)
            #torch.manual_seed(seed+1)  # for reproducibility
            #Y = torch.randn( chi+p, rho_fulls.shape[0] ,device=rho_fulls.device, dtype=rho_fulls.dtype)
            Y = torch.randn( chi+p, C_n1.shape[0] ,device=C_n1.device, dtype=C_n1.dtype)

    else:
        #with torch.no_grad():
        #have to reshape Pros_s0 and Projs_b0 due to in absorbing the T tensors
        #Projs_s0 = Projs_s0.reshape(rho_fulls.shape[1], chi)
        #Projs_s0 = rho_fulls.T @ (rho_fulls @ Projs_s0 )
        Projs_s0x = C_n4.T @ (C_n3.T @ (C_n2.T @ (C_n1.T @ (C_n1 @ (C_n2 @ (C_n3 @ (C_n4 @ Projs_s0)))))))
        #Projs_b0 = Projs_b0.reshape(chi, rho_fulls.shape[0])
        #Projs_b0 = (Projs_b0 @ rho_fulls) @ rho_fulls.T
        Projs_b0y = (((((((Projs_b0 @ C_n1) @ C_n2) @ C_n3) @ C_n4) @ C_n4.T) @ C_n3.T) @ C_n2.T) @ C_n1.T
        
        # use the provided projectors as initial guess
        X = Projs_s0x.clone().detach()
        Y = Projs_b0y.clone().detach()  # detach to avoid gradient tracking
        #try orthogonalizing the projectors with QR
        X, _ = QR.apply(X)
        Y, _ = QR.apply(Y.t())
        Y = Y.t()
        #print("Using provided projectors as initial guess for Nystrom method")
    #print(f"Using p={p} extra states for Nystrom method")
    #print(f"X shape: {X.shape}, Y shape: {Y.shape}")

    #check convergence of X and Y comparing to previous iteration Projs_s0 and Projs_b0

    #if Projs_s0 is not None and Projs_b0 is not None:
    #    delta_X = torch.norm(X - Projs_s0) / torch.norm(Projs_s0)
    #    delta_Y = torch.norm(Y - Projs_b0) / torch.norm(Projs_b0)
    #    print(f"convergence of X and Y: delta_X={delta_X:.6e}, delta_Y={delta_Y:.6e}")
    #    print(f"Projs_s0.T@X - I = {torch.norm(Projs_s0.T @ X - torch.eye(Projs_s0.shape[1], device=X.device, dtype=X.dtype)):.6e}")

    


    # Approximate the full environment using the Nystrom method
    #rho_approx =  Y @ rho_fulls @ X
    #rho_approx =  Y @ (C_n1 @ (C_n2 @ (C_n3 @ (C_n4 @ X))))
    Y12 = Y @ C_n1 @ C_n2
    X34 = C_n3 @ (C_n4 @ X)
    rho_approx = Y12 @ X34

    # Perform SVD on the approximated full environment
    #U, S, V = SVD.apply(rho_approx, chi)
    U, S, V = SVD_sign_flipped.apply(rho_approx, chi+p)
    Vh = V.transpose(-2,-1)  # transpose V to match the shape of Vh


    #truncate the singular values to chi
    S = S[:chi]



    eps = 1e-12
    S_inv_sqrt = torch.diag_embed(1 / torch.sqrt(S.clamp(min=eps)))

    X = X @ Vh.transpose(0,1)
    Y = U.transpose(0,1) @ Y

    #print("gauge fixing")
    #truncate Vh and U to chi
    Vh = Vh[:chi,:]
    U = U[:,:chi]

    #rint(f"shape of Vh: {Vh.shape}, shape of U: {U.shape}")
    #print(f"shape of X before truncation: {X.shape}, shape of Y before truncation: {Y.shape}")


    #Projs_s =  (rho_2 @ X @ Vh.transpose(0,1) )@ S_inv_sqrt # s corresponding to connecting to corners with smaller index
    #Projs_s =  C_n3 @ (C_n4 @ (X @ (Vh.transpose(0,1)@ S_inv_sqrt))) # s corresponding to connecting to corners with smaller index
    Projs_s =  X34 @ (Vh.transpose(0,1)@ S_inv_sqrt) # s corresponding to connecting to corners with smaller index
    #Projs_b = S_inv_sqrt @ U.transpose(0,1) @ Y@ rho_1 # b corresponding to connecting to corners with bigger index
    #Projs_b =  S_inv_sqrt @ U.transpose(0,1) @ Y @ C_n1 @ C_n2 # b corresponding to connecting to corners with bigger index
    Projs_b =  S_inv_sqrt @ U.transpose(0,1) @ Y12 # b corresponding to connecting to corners with bigger index

    return Projs_s, Projs_b, X, Y











def projector_nystrom_recycle_fast(C_n1,C_n2,C_n3,C_n4, chi, Projs_s0=None, Projs_b0=None, p=None):
    """
    Perform Nystrom method on the full environment and return the projectors.
    iterative process with rho.t@rho to refine the projectors to the top chi subspace
    
    Parameters:
        rho_fulls: full environment, shape (4, chi*D*D, chi*D*D)
        chi: bond dimension
    Returns:
        Projs_s: Projectors shape (4, chi*D*D, chi*D*D) {Pr2,Pd3, Pl4, Pu1}
        Projs_b: Projectors shape (4, chi*D*D, chi*D*D) {Pr3, Pd4, Pl1, Pu2}
    """ 

    #reshaping the C_ns to shape (4, chi*D*D, chi*D*D)
    C_n1 = C_n1.reshape(C_n1.shape[0]*C_n1.shape[1]*C_n1.shape[2], C_n1.shape[3]*C_n1.shape[4]*C_n1.shape[5])
    C_n2 = C_n2.reshape(C_n2.shape[0]*C_n2.shape[1]*C_n2.shape[2], C_n2.shape[3]*C_n2.shape[4]*C_n2.shape[5])
    C_n3 = C_n3.reshape(C_n3.shape[0]*C_n3.shape[1]*C_n3.shape[2], C_n3.shape[3]*C_n3.shape[4]*C_n3.shape[5])
    C_n4 = C_n4.reshape(C_n4.shape[0]*C_n4.shape[1]*C_n4.shape[2], C_n4.shape[3]*C_n4.shape[4]*C_n4.shape[5])


    #create random matrix for Nystrom method
    #start_time = time.time()
    #extra state dimension p
    if Projs_s0 is None and Projs_b0 is None:
        #print("Using random projectors for Nystrom method")
        with torch.no_grad():
            if p is None:
                #p = 10+0*int( 0.5*chi) 
                p = 2*chi  # number of extra random states for Nystrom method
            
            #seed = torch.randint(0, 10000, (1,)).item()  # random seed for reproducibility
            #print(f"Using random seed {seed} for Nystrom method")
            #seed  =4
            #torch.manual_seed(seed)  # for reproducibility
            #X = torch.randn(rho_fulls.shape[1],  chi+p, device=rho_fulls.device, dtype=rho_fulls.dtype)
            X = torch.randn(C_n4.shape[1],  chi+p, device=C_n4.device, dtype=C_n4.dtype)
            #torch.manual_seed(seed+1)  # for reproducibility
            #Y = torch.randn( chi+p, rho_fulls.shape[0] ,device=rho_fulls.device, dtype=rho_fulls.dtype)
            Y = torch.randn( chi+p, C_n1.shape[0] ,device=C_n1.device, dtype=C_n1.dtype)

    else:
        #check convergence of X and Y comparing to previous iteration Projs_s0 and Projs_b0

        #print("X and Y have converged, skipping Nystrom update")
        X = Projs_s0
        Y = Projs_b0



    # Approximate the full environment using the Nystrom method
    #rho_approx =  Y @ rho_fulls @ X
    #rho_approx =  Y @ (C_n1 @ (C_n2 @ (C_n3 @ (C_n4 @ X))))
    Y12 = Y @ C_n1 @ C_n2
    X34 = C_n3 @ (C_n4 @ X)
    rho_approx = Y12 @ X34

    # Perform SVD on the approximated full environment
    #U, S, V = SVD.apply(rho_approx, chi)
    device=C_n1.device
    timer = SegmentTimer(device)
    timer.start("svd")
    U, S, V = SVD_sign_flipped.apply(rho_approx, chi+p)
    timer.stop("svd")
    # Synchronize and compute time
    svd_s = timer.elapsed_s("svd")
    Vh = V.transpose(-2,-1)  # transpose V to match the shape of Vh


    #truncate the singular values to chi
    S = S[:chi]



    eps = 1e-12
    S_inv_sqrt = torch.diag_embed(1 / torch.sqrt(S.clamp(min=eps)))

    X = X @ Vh.transpose(0,1)
    Y = U.transpose(0,1) @ Y

    #print("gauge fixing")
    #truncate Vh and U to chi
    Vh = Vh[:chi,:]
    U = U[:,:chi]

    #rint(f"shape of Vh: {Vh.shape}, shape of U: {U.shape}")
    #print(f"shape of X before truncation: {X.shape}, shape of Y before truncation: {Y.shape}")


    #Projs_s =  (rho_2 @ X @ Vh.transpose(0,1) )@ S_inv_sqrt # s corresponding to connecting to corners with smaller index
    #Projs_s =  C_n3 @ (C_n4 @ (X @ (Vh.transpose(0,1)@ S_inv_sqrt))) # s corresponding to connecting to corners with smaller index
    Projs_s =  X34 @ (Vh.transpose(0,1)@ S_inv_sqrt) # s corresponding to connecting to corners with smaller index
    #Projs_b = S_inv_sqrt @ U.transpose(0,1) @ Y@ rho_1 # b corresponding to connecting to corners with bigger index
    #Projs_b =  S_inv_sqrt @ U.transpose(0,1) @ Y @ C_n1 @ C_n2 # b corresponding to connecting to corners with bigger index
    Projs_b =  S_inv_sqrt @ U.transpose(0,1) @ Y12 # b corresponding to connecting to corners with bigger index

    return Projs_s, Projs_b, X, Y



    











