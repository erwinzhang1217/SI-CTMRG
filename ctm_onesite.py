#CTM class for performing CTMRG on generic lattice

import torch
from torch import einsum
from torch.linalg import eigvalsh
from ops import QR, SYMEIG, SVD, SVD_sign_flipped
from sym import rot_90, testc4vsym, vertical_reflection, horizontal_reflection
import time
from generic_obs import observables, observablesJ1J2, observables_unbatched, observables_2x2, observables_tri_Heisenberg
from QRCTM import ctmrg_dl, enlarged_C_QR, enlarged_C_QR2
#from pepsflow.models.ctm import CtmSymmetric, CtmGeneral, CtmMirrorSymmetric
from projector_methods import projector_nystrom_iter_faster, projector_nystrom_recycle_fast, projector_svd_faster
from utils import chunked_einsum_pair, vprint

try:
    from omeinsum import OMEinsum
    OMEINSUM_AVAILABLE = True
except ImportError:
    OMEinsum = None
    OMEINSUM_AVAILABLE = False

#from pepsflow.models.tensors import Tensors
#from pepsflow.ipeps.ipeps import make_ipeps, iPEPS
import cotengra as ctg
import numpy as np
from torch.utils.checkpoint import checkpoint


diag = torch.diag
argsort= lambda x: torch.sort(x, dim=- 1, descending=True, stable=False, out=None)[1]
transpose = torch.permute



##### Saving environment snapshot for debugging #####
from pathlib import Path
def _cpu_copy(x):
    return x.detach().to('cpu', non_blocking=True).contiguous()




def _cpu_copy(x, *, dtype=None):
    y = x.detach().to('cpu', non_blocking=True).contiguous()
    return y.to(dtype) if (dtype is not None and y.dtype != dtype) else y


def init_random_product_CT(a,chi):
    r"""
    Build initial boundaries as trivial C and random T
    """
    #same dytpe and device as a
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    C=torch.zeros((chi,chi),device=device, dtype=a.dtype)
    C[0,0]=1.

    C = torch.rand(C.shape, device=device, dtype=a.dtype)  # randomize the corner tensor
    C = C / C.abs().amax()  # normalize the corner tensor to have maximum element 1
    
    T=torch.zeros((chi,chi,a.shape[4],a.shape[4]),device=device, dtype=a.dtype)
    #set seed
    torch.manual_seed(0)
    T[0,0,:,:]= torch.rand(a.shape[4],a.shape[4])

    return C,T


# initialization respecting bracket sym
def init_random_braket_CT(a,chi):
    r"""
    Build initial boundaries respecting bracket symmetry
    """
    C= einsum('suldr,sulxy->dxry',a,a.conj()).reshape(a.shape[3]**2,a.shape[4]**2)

    T = einsum('suldr,sxlyz->uxdyrz',a,a.conj()).reshape(a.shape[1]**2,a.shape[3]**2,a.shape[4],a.shape[4])
    
    #T = (T + T.transpose(2,3))/2
    return C,T

def dl_aadag(a):
    return einsum('suldr,sxyzw->uxlydzrw',a,a.conj()).reshape([a.shape[1]**2,]*4)



def enlarged_C_dl(A,C,Tu, Tl):
    r"""
    Build enlarged corner tensor
    
        C----1 1(0)---T--2(1) = C'==2,7
        0          3(2)4(3)     ||
        0(1)          3(0)      14,6
        T--5(2) 5(1)--A--7(3)
         --15(3)   
        14(0)          6(2) 
    """
    #C_n = einsum(C,(0,1),T,(1,2,3),(0,2,3)) this step should be done in enlarged_C_QR
    #and get back from reshaping
    CT = einsum(C,(0,1),Tu,(1,2,3,4),(0,3,4,2))
    C_n = einsum(CT,(0,3,4,2),Tl,(14,0,5,15),(14,5,15,3,4,2))

    #contract with A
    C_n = einsum(C_n,(14,5,15,3,4,2),A,(11,3,5,6,7),(14,15,11,6,7,4,2))
    #contraction with Ad
    C_n = einsum(C_n,(14,15,11,6,7,4,2),A.conj(),(11,4,15,10,13),(14,6,10,2,7,13))




    return C_n


def enlarged_C_dl_chunk(A, C, Tu, Tl, chunk_size=16):
    r"""
    Build enlarged corner tensor (chunked version to reduce peak GPU memory).

    Identical to enlarged_C_dl but the final A^dag contraction is split into
    chunks along a contracted index via chunked_einsum_pair.

        C----1 1(0)---T--2(1) = C'==2,7
        0          3(2)4(3)     ||
        0(1)          3(0)      14,6
        T--5(2) 5(1)--A--7(3)
         --15(3)   
        14(0)          6(2) 
    """
    CT = einsum(C,(0,1),Tu,(1,2,3,4),(0,3,4,2))
    C_n = einsum(CT,(0,3,4,2),Tl,(14,0,5,15),(14,5,15,3,4,2))

    C_n = einsum(C_n,(14,5,15,3,4,2),A,(11,3,5,6,7),(14,15,11,6,7,4,2))

    # C_n: (14,15,11,6,7,4,2) -> abcdefg
    # A*:  (11, 4,15,10,13)   -> cfbhi
    # out: (14, 6,10, 2,7,13) -> adhgei
    C_n = chunked_einsum_pair(
        'abcdefg,cfbhi->adhgei',
        C_n,
        A.conj(),
        chunk_size=chunk_size,
    )

    return C_n


def enlarged_C_dl_chunk_v2(A, C, Tu, Tl, chunk_size=16):
    r"""
    Build enlarged corner tensor with lower peak memory than enlarged_C_dl_chunk.

    This version fuses the A/A^dag contractions into a single 4-input contraction and
    chunks over the leading output leg coming from Tl, so the intermediate
    (14,15,11,6,7,4,2) tensor is never materialized at full size.
    """
    CT = einsum(C, (0, 1), Tu, (1, 2, 3, 4), (0, 3, 4, 2))

    chunks = []
    for start in range(0, Tl.shape[0], chunk_size):
        end = min(start + chunk_size, Tl.shape[0])
        Tl_chunk = Tl.narrow(0, start, end - start)
        C_chunk = einsum(
            "abcd,eafg,hbfij,hcgkl->eikdjl",
            CT,
            Tl_chunk,
            A,
            A.conj(),
        )
        chunks.append(C_chunk)

    return torch.cat(chunks, dim=0)


def absorb_T_QR_dl(As, Ts, Projs_s, Projs_b):
    r"""
    Aborb and compress half-row/-column tensor given optimal projector of enlarged corner
    
        16(3)
        Q
        |---------\   
        1(0)       3(1)
        1          3(0)      1
        T--2 2(1)--A--6(3) = T--2
        0          5(2)      0
        0          5(1)
        |----------/
        Q^\dag
        7(3)
    """

    T_n = einsum(Ts,(0,1,2,15),Projs_s,(1,3,4,16),(0,2,15,3,4,16))
    T_n = einsum(T_n,(0,2,15,3,4,16),As,(11,3,2,5,6),(0,15,5,11,6,4,16))
    #contraction with Ad
    T_n = einsum(T_n,(0,15,5,11,6,4,16),As.conj(),(11,4,15,10,14),(0,5,10,6,14,16))
    #contraction with Q
    #T_n = einsum(T_n,(0,5,10,6,14,16),Q.conj(),(0,5,10,7),(7,16,6,14))
    T_n = einsum(T_n,(0,5,10,6,14,16),Projs_b.conj(),(7,0,5,10),(7,16,6,14))



    return T_n


def absorb_T_QR_dl_chunk(As, Ts, Projs_s, Projs_b, use_omeinsum=False, omeinsum_batch_size=4):
    r"""
    Aborb and compress half-row/-column tensor given optimal projector of enlarged corner
    
        16(3)
        Q
        |---------\   
        1(0)       3(1)
        1          3(0)      1
        T--2 2(1)--A--6(3) = T--2
        0          5(2)      0
        0          5(1)
        |----------/
        Q^\dag
        7(3)
    """
    T_n = einsum(Ts,(0,1,2,15),Projs_s,(1,3,4,16),(0,2,15,3,4,16))
    T_n = einsum(T_n,(0,2,15,3,4,16),As,(11,3,2,5,6),(0,15,5,11,6,4,16))
    # contraction with Ad: use omeinsum (chunked + path-optimized) or chunked_einsum_pair
    if use_omeinsum and OMEINSUM_AVAILABLE and T_n.is_cuda:
        # block_dim 'a' is in output and only in first tensor; chunk along it to reduce peak memory
        omeinsum_fn = OMEinsum(
            "abcdefg,dfbjl->acjelg",
            block_dim="a",
            batch_size=omeinsum_batch_size,
            use_checkpoint=False,
            log_path=False,
        )
        T_n_chunk = omeinsum_fn(T_n, As.conj())
    else:
        T_n_chunk = chunked_einsum_pair(
            "abcdefg,dfbjl->acjelg",
            T_n,
            As.conj(),
            chunk_size=omeinsum_batch_size if (use_omeinsum and not OMEINSUM_AVAILABLE) else 4,
        )
    #contraction with Q
    #T_n = einsum(T_n,(0,5,10,6,14,16),Q.conj(),(0,5,10,7),(7,16,6,14))
    T_n_chunk = einsum(T_n_chunk,(0,5,10,6,14,16),Projs_b.conj(),(7,0,5,10),(7,16,6,14))



    return T_n_chunk


def absorb_T_QR_dl_chunk_v2(As, Ts, Projs_s, Projs_b, chunk_size=4):
    r"""
    Lower-memory version of absorb_T_QR_dl_chunk.

    Compared to absorb_T_QR_dl_chunk, this version fuses all contractions after the
    chunking point and chunks along the leading output projector leg, so neither
    the (0,2,15,3,4,16) nor the (0,15,5,11,6,4,16) intermediates are materialized
    at full size.
    """
    chunks = []
    for start in range(0, Projs_b.shape[0], chunk_size):
        end = min(start + chunk_size, Projs_b.shape[0])
        Projs_b_chunk = Projs_b.narrow(0, start, end - start)
        T_chunk = einsum(
            "abcd,befg,hecij,hfdkl,maik->mgjl",
            Ts,
            Projs_s,
            As,
            As.conj(),
            Projs_b_chunk.conj(),
        )
        chunks.append(T_chunk)

    return torch.cat(chunks, dim=0)



def subspace_principal_angles(U1: torch.Tensor, U2: torch.Tensor):
    """
    U1: (m x r1), U2: (m x r2), with orthonormal columns (on any device).
    Returns:
        theta: principal angles (radians), same device as inputs
        s:     singular values (cos(theta))
    """
    # Make sure we're on same device / dtype
    U2 = U2.to(device=U1.device, dtype=U1.dtype)

    # M is r1 x r2 (small) but computed on GPU
    M = U1.mT @ U2  # use .mT for generality

    # singular values (PyTorch-native, GPU accelerated)
    #u,s,vh = torch.linalg.svd(M, full_matrices=False)
    q,r = QR.apply(M)

    s = torch.diag(r).abs()

    # clamp to avoid numerical issues
    s = s.clamp(min=-1.0, max=1.0)

    theta = torch.arccos(s)  # principal angles in radians
    return theta, s


def truncated_subspace_affinity(U1: torch.Tensor, U2: torch.Tensor, chi: int):
    _, s = subspace_principal_angles(U1, U2)
    s = s[:chi]
    return (s.pow(2).mean())


# map string -> integer id (frozen per iter)
_METHOD2ID = {
    "svd": 0,
    "nystrom_iter_faster": 1,
    "nystrom_recycle_fast": 2,
    # add whatever you use
}

def _id2method(method_id: int) -> str:
    # keep inverse lookup in one place
    for k, v in _METHOD2ID.items():
        if v == method_id:
            return k
    raise KeyError(f"Unknown method id: {method_id}")


class CTM:
    def __init__(self, chi, A, D, Cs=None,Ts=None,Xs=None,Ys=None, projector_method='svd', oversampling_p=50, **kwargs):
        self.lattice = None  # Define your lattice structure here
        self.chi = chi
        self.env = None
        self.Projector = None # Projector for the renormalization step
        self.Cs = Cs # corner tensors
        self.Ts = Ts # edge tensors
        self.Xs = Xs  # random sketch matrices for Nystrom method
        self.Ys = Ys  # random sketch matrices for Nystrom method
        vprint(f"check if Xs and Ys are provided: Xs={self.Xs is not None}, Ys={self.Ys is not None}")
        self.A = A # bulk tensors
        self.projector_method = projector_method  # 'svd' or 'nystrom'
        self.Pl1 = self.Pl4 = self.Pd3 = self.Pd4 = self.Pr2 = self.Pr3 = self.Pu1 = self.Pu2 = None  # Projectors for the corners
        self.Pl1_p = self.Pl4_p = self.Pd3_p = self.Pd4_p = self.Pr2_p = self.Pr3_p = self.Pu1_p = self.Pu2_p = None  # Previous Projectors for compression
        self.n_ctm_step = 0

        if self.A is None:
           self.A = torch.randn((2, D, D, D, D))

        # Initialize the environment tensors
        if self.Cs is not None and self.Ts is not None:
            self.C1, self.C2, self.C3, self.C4 = self.Cs
            self.T1, self.T2, self.T3, self.T4 = self.Ts

        # Initialize the random sketch matrices for Nystrom method_ iter
        if self.Xs is not None and self.Ys is not None:
            self.Xr, self.Xd, self.Xl, self.Xu = self.Xs
            self.Yr, self.Yd, self.Yl, self.Yu = self.Ys 
        else:
            self.Xr = self.Xd = self.Xl = self.Xu = None
            self.Yr = self.Yd = self.Yl = self.Yu = None

        self.rho_approx1234 = self.rho_approx2341 = self.rho_approx3412 = self.rho_approx4123 = None

        # Initialize PZLR for Block Golub Kahan bidiagonalization
        self.PZLR_u = self.PZLR_l = self.PZLR_d = self.PZLR_r = None

        self.oversampling_p = oversampling_p  # oversampling parameter for Nystrom method
        self.ctm_max_iter = kwargs.get('ctm_max_iter', 15)
        self.use_checkpoint = kwargs.get('use_checkpoint', False)
        self.use_T_einsum = kwargs.get('use_T_einsum', False)
        self.use_omeinsum = kwargs.get('use_omeinsum', False)
        self.use_C_chunkeinsum = kwargs.get('use_C_chunkeinsum', False)
        self.rsvd_n_iter = kwargs.get('rsvd_n_iter', 2)
        self.subspace_tol = float(kwargs.get('subspace_tol', 1e-3))

        self.delta_p = None  # convergence measure for Nystrom method
        self.use_diag_refl_sym = kwargs.get('use_diag_refl_sym', False)
        # When use_diag_refl_sym=True the following symmetry is enforced at each step:
        #   _symmetrize_env / _derive_sym_env  : C3=C1^T, T2=T1.perm(1,0,2,3), T3=T4.perm(1,0,2,3)
        #   get_Projector / get_Projector_ckpt : after computing right (Pr2,Pr3,Xr,Yr) and left
        #       (Pl4,Pl1,Xl,Yl) projectors independently, the up and down projectors are
        #       *derived* from them via the transpose relation (M_up = M_right^T):
        #           Pu1 = Pr3.T,  Pu2 = Pr2.T,  Xu = Yr.T,  Yu = Xr.T
        #           Pd3 = Pl1.T,  Pd4 = Pl4.T,  Xd = Yl.T,  Yd = Xl.T
        #   renormalisation : T2, T3, C3 are skipped (derived by _derive_sym_env);
        #       Pr2,Pd3,Pr3,Pd4 are not reshaped (not used for edge tensor absorption).

        vprint(f"oversampling p for Nystrom method: {self.oversampling_p}")
        vprint(f"projector method: {self.projector_method}")
        vprint(f"checkpointing: {self.use_checkpoint}")
        vprint(f"subspace convergence tol: {self.subspace_tol:.3e}")

    _METHOD2ID = {
        "svd": 0,
        "nystrom_iter_faster": 1,
        "nystrom_recycle_fast": 2,
    }
    _ID2METHOD = {v: k for k, v in _METHOD2ID.items()}

    @staticmethod
    def _id2method(method_id: int) -> str:
        return CTM._ID2METHOD[method_id]


    def init_env_batched(self):
        #C, T = init_random_product_CT(self.A, self.chi)
        C, T = init_random_braket_CT(self.A, self.chi)
        #C1 = C2 = C3 = C4 = C
        self.C1 = self.C2 = self.C3 = self.C4 = C
        #T1 = T2 = T3 = T4 = T
        self.T1 = self.T2 = self.T3 = self.T4 = T

        vprint(f"inital C first 10 elements: { C.abs().diag().sort().values[10:]/C.abs().diag().max()}")
    
    def init_random_braket_CT_generic(self):
        r"""
        Build initial boundaries respecting bracket symmetry for generic tensors
        """
        aadag = dl_aadag(self.A)
        self.C1 = ctg.einsum("abca->bc", aadag)
        self.C2 = ctg.einsum("aabc->bc", aadag)
        self.C3 = ctg.einsum("baac->bc", aadag) 
        self.C4 = ctg.einsum("bcaa->bc", aadag) 
        #   __            __                              [χ, χ]   [χ, χ]   [χ, χ]   [χ, χ]
        #  |  |          |  |       |          |                                |      |
        #  -- o -- ,  -- o -- ,  -- o -- ,  -- o --   🡺   o -- ,   -- o ,   -- o ,    o --   
        #     |          |          |__|    |__|           |           |

        #C= einsum('suldr,sulxy->dxry',a,a.conj()).reshape(a.shape[3]**2,a.shape[4]**2)
        a = self.A

        T = einsum('suldr,sxlyz->uxdyrz',a,a.conj()).reshape(a.shape[1]**2,a.shape[3]**2,a.shape[4],a.shape[4])

        T4 = ctg.einsum("abcd->acd", aadag)


        self.T1 = ctg.einsum("abcd->bcd", aadag).permute(0,2,1).reshape(a.shape[1]**2,a.shape[3]**2,a.shape[4],a.shape[4])
        self.T2 = ctg.einsum("abcd->acd", aadag).permute(1,0,2).reshape(a.shape[1]**2,a.shape[3]**2,a.shape[4],a.shape[4])
        self.T3 = ctg.einsum("abcd->abd", aadag).permute(2,1,0).reshape(a.shape[1]**2,a.shape[3]**2,a.shape[4],a.shape[4])
        self.T4 = ctg.einsum("abcd->abc", aadag).permute(0,2,1).reshape(a.shape[1]**2,a.shape[3]**2,a.shape[4],a.shape[4])
        vprint("T4 shape from ctg:", T4.shape)
        #permute T4
        #T4 = T4.permute(0,2,1)

        #compare T4 with T
        vprint(f"max element of T4: {T4.abs().amax().item()} max element of T: {T.abs().amax().item()}")
        #renormalize T4 and T

       # T4 = T4 / T4.abs().amax()
       # T = T / T.abs().amax()
        # print("shapes of T4 and T:", T4.shape, T.shape)
        vprint("differnce between T4 and T:", torch.norm(T4 - T.reshape(a.shape[1]**2,a.shape[3]**2,a.shape[4]*a.shape[4])))
        
        #T = (T + T.transpose(2,3))/2
        #return C,T
        #self.T1 = self.T2 = self.T3 = self.T4 = T4.reshape(a.shape[1]**2,a.shape[3]**2,a.shape[4],a.shape[4])
    




    def _symmetrize_env(self):
        r"""
        Enforce the NE diagonal reflection symmetry (u↔r, l↔d) on the environment tensors.

        Under this reflection the lattice maps as:
            C1(ul) ↔ C3(br)  →  C1 = C3^T
            C2(ur) → C2(ur)  →  C2 = C2^T  (symmetric matrix)
            C4(bl) → C4(bl)  →  C4 = C4^T  (symmetric matrix)
            T1(top) ↔ T2(right)  →  T1[i,j,d,d*] = T2[j,i,d,d*]
            T3(bot) ↔ T4(left)   →  T3[i,j,d,d*] = T4[j,i,d,d*]

        Applied after each CTM renormalization step so environment stays in the
        symmetric subspace throughout optimization.
        """
        # Corners
        self.C2 = (self.C2 + self.C2.T) / 2
        self.C4 = (self.C4 + self.C4.T) / 2
        C1_sym = (self.C1 + self.C3.T) / 2
        self.C1 = C1_sym
        self.C3 = C1_sym.T

        # Transfer matrices: T[chi_a, chi_b, D, D*]
        T1_sym = (self.T1 + self.T2.permute(1, 0, 2, 3)) / 2
        self.T1 = T1_sym
        self.T2 = T1_sym.permute(1, 0, 2, 3)

        T3_sym = (self.T3 + self.T4.permute(1, 0, 2, 3)) / 2
        self.T3 = T3_sym
        self.T4 = T3_sym.permute(1, 0, 2, 3)

    def _derive_sym_env(self):
        r"""
        Derive the dependent environment tensors exactly from the independent ones
        under the NE diagonal reflection symmetry (u↔r, l↔d).

        Independent:  C1, C2, C4, T1, T4
        Derived:      C3 = C1^T
                      T2[i,j,d,d*] = T1[j,i,d,d*]  (swap chi-indices)
                      T3[i,j,d,d*] = T4[j,i,d,d*]

        C2 and C4 map to themselves under the reflection so are symmetrised in-place.

        Use this after the first CTM step in place of _symmetrize_env(): it sets
        the dependent tensors exactly rather than averaging, removing one source of
        numerical noise.  _symmetrize_env() is still useful for the very first call
        when loading from an asymmetric checkpoint (it averages C1 with C3^T etc.
        to cleanly project into the symmetric subspace).

        Note: the full renormalisation step still computes C_n3, Pr2/Pr3, Pd3/Pd4
        and updates C3, T2, T3 from scratch before this method overwrites them.
        Skipping those redundant computations is left as a future optimisation —
        see the TODO comment in renormalisation().
        """
        # C2, C4 are self-mapped — symmetrise in-place
        self.C2 = (self.C2 + self.C2.T) / 2
        self.C4 = (self.C4 + self.C4.T) / 2
        # C3 derived exactly from C1 (no averaging)
        self.C3 = self.C1.T
        # T2, T3 derived exactly from T1, T4 (swap chi-index pair)
        self.T2 = self.T1.permute(1, 0, 2, 3)
        self.T3 = self.T4.permute(1, 0, 2, 3)

    def get_enlarged_corner(self):
        r"""
        Returns the enlarged corner tensor for the CTMRG algorithm.

        (create batch version of code to optimize performance for GPU)

        The idea is to use rotation to get all corners with same linalg op(this probably does not work for symmetric cases)

        Parameters:
            Cs corners: a list of corner tensors, each with shape (bond_dim, bond_dim), {C1, C2, C3, C4}
            Ts edge tensors: a list of tensors, each with shape (bond_dim, bond_dim), {T1, T2, T3, T4}

        Further to be developed: option to use loop instead of batched operation for memory efficiency
    
        """

        #Cs =[C1, C2, C3, C4]
        #Ts = [T1, T2, T3, T4]

        # local handle so we don't mutate self.A
        A = self.A

        # shorthand
        C1, C2, C3, C4 = self.C1, self.C2, self.C3, self.C4
        T1, T2, T3, T4 = self.T1, self.T2, self.T3, self.T4

        enlarged_C_dl_fn = enlarged_C_dl_chunk_v2 if self.use_C_chunkeinsum else enlarged_C_dl
        C_n1 = enlarged_C_dl_fn(A, C1, T1,T4)
        # rotate A to ruld
        A1 = A.permute(0, 4,1,2,3)  # rotate A to ruld
        C_n2 = enlarged_C_dl_fn(A1, C2, T2,T1)
        # rotate A to drul
        #A2 = A.permute(0, 3,4,1,2)  # rotate A to drul
        if self.use_diag_refl_sym:
            # Under NE diagonal symmetry C_n3_mat = C_n1_mat.T, which in the
            # 6-index tensor is a free permutation swapping the row/col index groups.
            C_n3 = C_n1.permute(3, 4, 5, 0, 1, 2)
        else:
            A2 = A.permute(0, 3,4,1,2)  # rotate A to drul
            C_n3 = enlarged_C_dl_fn(A2, C3, T3,T2)
        # rotate A to ldru
        A3 = A.permute(0, 2,3,4,1)  # rotate A to ldru
        C_n4 = enlarged_C_dl_fn(A3, C4, T4,T3)
        # rotate A back to uldr

        return C_n1, C_n2, C_n3, C_n4

    def get_enlarged_corner_ckpt(self, Cs, Ts):
        r"""
        Returns the enlarged corner tensor for the CTMRG algorithm.

        (create batch version of code to optimize performance for GPU)

        The idea is to use rotation to get all corners with same linalg op(this probably does not work for symmetric cases)

        Parameters:
            Cs corners: a list of corner tensors, each with shape (bond_dim, bond_dim), {C1, C2, C3, C4}
            Ts edge tensors: a list of tensors, each with shape (bond_dim, bond_dim), {T1, T2, T3, T4}

        Further to be developed: option to use loop instead of batched operation for memory efficiency
    
        """

        #Cs =[C1, C2, C3, C4]
        #Ts = [T1, T2, T3, T4]

        # local handle so we don't mutate self.A
        A = self.A

        # shorthand
        #C1, C2, C3, C4 = self.C1, self.C2, self.C3, self.C4
        #T1, T2, T3, T4 = self.T1, self.T2, self.T3, self.T4

        C1, C2, C3, C4 = Cs
        T1, T2, T3, T4 = Ts

        enlarged_C_dl_fn = enlarged_C_dl_chunk if self.use_C_chunkeinsum else enlarged_C_dl
        C_n1 = enlarged_C_dl_fn(A, C1, T1,T4)
        # rotate A to ruld
        A1 = A.permute(0, 4,1,2,3)  # rotate A to ruld
        C_n2 = enlarged_C_dl_fn(A1, C2, T2,T1)
        # rotate A to drul
        if self.use_diag_refl_sym:
            # Under NE diagonal symmetry C_n3_mat = C_n1_mat.T, which in the
            # 6-index tensor is a free permutation swapping the row/col index groups.
            C_n3 = C_n1.permute(3, 4, 5, 0, 1, 2)
        else:
            A2 = A.permute(0, 3,4,1,2)  # rotate A to drul
            C_n3 = enlarged_C_dl_fn(A2, C3, T3,T2)
        # rotate A to ldru
        A3 = A.permute(0, 2,3,4,1)  # rotate A to ldru
        C_n4 = enlarged_C_dl_fn(A3, C4, T4,T3)
        # rotate A back to uldr


        return C_n1, C_n2, C_n3, C_n4


    def get_Projector_ckpt(self,chi, Cs=None, Ts=None, Xs=None, Ys=None, projector_method='nystrom_iter_faster'):
        """
        Returns the Projector and enlarged corners for the CTMRG algorithm.
        convention: {Pu,Pl, Pd,Pr} :  on up, left, down, right edges
        set corners: {C1, C2, C3, C4} : up-left, up-right, down-right, down-left

        C1 ----- C2
        |         |
        |         |
        C4 ----- C3

        
        Therefore total 8 projectors for matching the corresponding subspaces of corners

        C1 - Pu1 - Pu2 - T - Pu1 - Pu2 - C2
        


        {Pu1,Pu2, Pl1, Pl4, Pd4, Pd3, Pr2, Pr3} :  on up, left, down, right edges

        returns:
            Projs_s: Projectors shape (4, chi*D*D, chi*D*D) {Pr2,Pd3, Pl4, Pu1}
            Projs_b: Projectors shape (4, chi*D*D, chi*D*D) {Pr3, Pd4, Pl1, Pu2}
            C_ns: enlarged corner tensor, shape (4, chi,D,D, chi,D,D)
        """
        # get the enlarged corners
        if Cs is not None and Ts is not None:
            C_n1, C_n2, C_n3, C_n4 = self.get_enlarged_corner_ckpt(Cs, Ts)
        else:
            C_n1, C_n2, C_n3, C_n4 = self.get_enlarged_corner()

        #get Xs and Ys
        if Xs[0] is not None and Ys[0] is not None:
            Xr, Xd, Xl, Xu = Xs
            Yr, Yd, Yl, Yu = Ys
            #check if Xs and Ys match the required shapes compared to C_n
            if Xr.shape[0] != C_n4.shape[3]*C_n4.shape[4]*C_n4.shape[5] or Yr.shape[1] != C_n1.shape[0]*C_n1.shape[1]*C_n1.shape[2]:
                Xr = Xd = Xl = Xu = None
                Yr = Yd = Yl = Yu = None
                vprint("Xs and Ys are NONE!")
        else:
            Xr = Xd = Xl = Xu = None
            Yr = Yd = Yl = Yu = None


        if projector_method == 'svd':
            projector_get = projector_svd_faster
            #print("Using SVD method for projectors")

            # get the projectors using SVD or Nystrom method
            Pr2, Pr3 = projector_get(C_n1, C_n2, C_n3, C_n4, chi, Xr, Yr, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                Pd3, Pd4 = projector_get(C_n2, C_n3, C_n4, C_n1, chi, Xd, Yd, p=self.oversampling_p)
            Pl4, Pl1 = projector_get(C_n3, C_n4, C_n1, C_n2, chi, Xl, Yl, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                Pu1, Pu2 = projector_get(C_n4, C_n1, C_n2, C_n3, chi, Xu, Yu, p=self.oversampling_p)
        


        if projector_method == 'nystrom_recycle_fast':
            projector_get = projector_nystrom_recycle_fast
            #print("Using Nystrom method for projectors")

            # get the projectors using SVD or Nystrom method
            Pr2, Pr3,Xr,Yr = projector_get(C_n1, C_n2, C_n3, C_n4, chi, Xr, Yr, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                Pd3, Pd4,Xd,Yd = projector_get(C_n2, C_n3, C_n4, C_n1, chi, Xd, Yd, p=self.oversampling_p)
            Pl4, Pl1,Xl,Yl = projector_get(C_n3, C_n4, C_n1, C_n2, chi, Xl, Yl, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                Pu1, Pu2,Xu,Yu = projector_get(C_n4, C_n1, C_n2, C_n3, chi, Xu, Yu, p=self.oversampling_p)




        if projector_method == 'nystrom_iter_faster':
            projector_get = projector_nystrom_iter_faster
            #print("Using Nystrom method for projectors with iteration")

            # get the projectors using SVD or Nystrom method
            Pr2, Pr3,Xr,Yr = projector_get(C_n1, C_n2, C_n3, C_n4, chi, Xr, Yr, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                Pd3, Pd4,Xd,Yd = projector_get(C_n2, C_n3, C_n4, C_n1, chi, Xd, Yd, p=self.oversampling_p)
            Pl4, Pl1,Xl,Yl = projector_get(C_n3, C_n4, C_n1, C_n2, chi, Xl, Yl, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                Pu1, Pu2,Xu,Yu = projector_get(C_n4, C_n1, C_n2, C_n3, chi, Xu, Yu, p=self.oversampling_p)

        # Enforce NE diagonal symmetry on projectors and X/Y sketches.
        # Under u<->r, l<->d reflection: M_up = M_right^T, so
        #   Pu1 = Pr3.T,  Pu2 = Pr2.T,  Xu = Yr.T,  Yu = Xr.T
        #   Pd3 = Pl1.T,  Pd4 = Pl4.T,  Xd = Yl.T,  Yd = Xl.T
        if self.use_diag_refl_sym:
            Pu1 = Pr3.T
            Pu2 = Pr2.T
            Xu = Yr.T if Yr is not None else None
            Yu = Xr.T if Xr is not None else None
            Pd3 = Pl1.T
            Pd4 = Pl4.T
            Xd = Yl.T if Yl is not None else None
            Yd = Xl.T if Xl is not None else None

        #store the Xs and Ys back to self
        Xs = [Xr, Xd, Xl, Xu]
        Ys = [Yr, Yd, Yl, Yu]

        Projs_s = [Pr2, Pd3, Pl4, Pu1]
        Projs_b = [Pr3, Pd4, Pl1, Pu2]


        return  C_n1, C_n2, C_n3, C_n4, Xs, Ys, Projs_s, Projs_b
        
    def get_Projector(self,chi):
        """
        Returns the Projector and enlarged corners for the CTMRG algorithm.
        convention: {Pu,Pl, Pd,Pr} :  on up, left, down, right edges
        set corners: {C1, C2, C3, C4} : up-left, up-right, down-right, down-left

        C1 ----- C2
        |         |
        |         |
        C4 ----- C3

        
        Therefore total 8 projectors for matching the corresponding subspaces of corners

        C1 - Pu1 - Pu2 - T - Pu1 - Pu2 - C2
        


        {Pu1,Pu2, Pl1, Pl4, Pd4, Pd3, Pr2, Pr3} :  on up, left, down, right edges

        returns:
            Projs_s: Projectors shape (4, chi*D*D, chi*D*D) {Pr2,Pd3, Pl4, Pu1}
            Projs_b: Projectors shape (4, chi*D*D, chi*D*D) {Pr3, Pd4, Pl1, Pu2}
            C_ns: enlarged corner tensor, shape (4, chi,D,D, chi,D,D)
        """
        # get the enlarged corners
        C_n1, C_n2, C_n3, C_n4 = self.get_enlarged_corner()

        if self.Xr is not None and self.Yr is not None:

            #check if Xs and Ys match the required shapes compared to C_n
            if self.Xr.shape[0] != C_n4.shape[3]*C_n4.shape[4]*C_n4.shape[5] or self.Yr.shape[1] != C_n1.shape[0]*C_n1.shape[1]*C_n1.shape[2]:
                vprint(f"Xr shape: {self.Xr.shape}, required shape: {(C_n4.shape[3]*C_n4.shape[4]*C_n4.shape[5], self.oversampling_p)}")
        

                
                self.Xr = self.Xd = self.Xl = self.Xu = None
                self.Yr = self.Yd = self.Yl = self.Yu = None

                vprint("Xs and Ys are NONE!") 



        if self.projector_method == 'nystrom_recycle_fast':
            projector_get = projector_nystrom_recycle_fast
            #print("Using Nystrom method for projectors")

            # get the projectors using SVD or Nystrom method
            self.Pr2, self.Pr3,self.Xr,self.Yr = projector_get(C_n1, C_n2, C_n3, C_n4, chi, self.Xr, self.Yr, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                self.Pd3, self.Pd4,self.Xd,self.Yd = projector_get(C_n2, C_n3, C_n4, C_n1, chi, self.Xd, self.Yd, p=self.oversampling_p)
            self.Pl4, self.Pl1,self.Xl,self.Yl = projector_get(C_n3, C_n4, C_n1, C_n2, chi, self.Xl, self.Yl, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                self.Pu1, self.Pu2,self.Xu,self.Yu = projector_get(C_n4, C_n1, C_n2, C_n3, chi, self.Xu, self.Yu, p=self.oversampling_p)

            



        


        if self.projector_method == 'nystrom_iter_faster':
            projector_get = projector_nystrom_iter_faster
            #print("Using Nystrom method for projectors with iteration")



            # get the projectors using SVD or Nystrom method
            self.Pr2, self.Pr3,self.Xr,self.Yr = projector_get(C_n1, C_n2, C_n3, C_n4, chi, self.Xr, self.Yr, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                self.Pd3, self.Pd4,self.Xd,self.Yd = projector_get(C_n2, C_n3, C_n4, C_n1, chi, self.Xd, self.Yd, p=self.oversampling_p)
            self.Pl4, self.Pl1,self.Xl,self.Yl = projector_get(C_n3, C_n4, C_n1, C_n2, chi, self.Xl, self.Yl, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                self.Pu1, self.Pu2,self.Xu,self.Yu = projector_get(C_n4, C_n1, C_n2, C_n3, chi, self.Xu, self.Yu, p=self.oversampling_p)

        if self.projector_method == 'svd':
            projector_get = projector_svd_faster
            #print("Using Nystrom method for projectors with iteration")



            # get the projectors using SVD or Nystrom method
            self.Pr2, self.Pr3 = projector_get(C_n1, C_n2, C_n3, C_n4, chi, self.Xr, self.Yr, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                self.Pd3, self.Pd4 = projector_get(C_n2, C_n3, C_n4, C_n1, chi, self.Xd, self.Yd, p=self.oversampling_p)
            self.Pl4, self.Pl1 = projector_get(C_n3, C_n4, C_n1, C_n2, chi, self.Xl, self.Yl, p=self.oversampling_p)
            if not self.use_diag_refl_sym:
                self.Pu1, self.Pu2 = projector_get(C_n4, C_n1, C_n2, C_n3, chi, self.Xu, self.Yu, p=self.oversampling_p)




        



        # Enforce NE diagonal symmetry on projectors and X/Y sketches.
        # Under u<->r, l<->d reflection: M_up = M_right^T, so
        #   Pu1 = Pr3.T,  Pu2 = Pr2.T,  Xu = Yr.T,  Yu = Xr.T
        #   Pd3 = Pl1.T,  Pd4 = Pl4.T,  Xd = Yl.T,  Yd = Xl.T
        if self.use_diag_refl_sym:
            self.Pu1 = self.Pr3.T
            self.Pu2 = self.Pr2.T
            self.Xu = self.Yr.T if self.Yr is not None else None
            self.Yu = self.Xr.T if self.Xr is not None else None
            self.Pd3 = self.Pl1.T
            self.Pd4 = self.Pl4.T
            self.Xd = self.Yl.T if self.Yl is not None else None
            self.Yd = self.Xl.T if self.Xl is not None else None

        return  C_n1, C_n2, C_n3, C_n4

    


    def renormalisation(self,chi):
        r"""
        Perform the renormalization step of the CTMRG algorithm.
        
        This step involves applying the Projector to the environment tensors and updating the environment tensors.

        Parameters:
            chi: bond dimension
            As: list of A tensors, each rotated by 90 degrees, {A1, A2, A3, A4}
            Cs: list of corner tensors, each with shape (bond_dim, bond_dim), {C1, C2, C3, C4}
            Ts: list of edge tensors, each with shape (chi,chi,D,D), {T1, T2, T3, T4}
        
        Returns:
            updated environment tensors
        """
        # get the Projector to update the environment tensors (batched operation)
        
        #Projs_s, Projs_b, C_ns = get_Projector(chi, As, Cs, Ts)
        #reshape C_ns to shape (4, chi*D*D, chi*D*D)
        
        C_n1, C_n2, C_n3, C_n4 = self.get_Projector(self.chi)

        C_n1_leg0 = C_n1.shape[0]
        C_n2_leg0 = C_n2.shape[0]
        C_n3_leg0 = C_n3.shape[0]
        C_n4_leg0 = C_n4.shape[0]


        C_n1 = C_n1.reshape(C_n1.shape[0]*C_n1.shape[1]*C_n1.shape[2], C_n1.shape[3]*C_n1.shape[4]*C_n1.shape[5])
        C_n2 = C_n2.reshape(C_n2.shape[0]*C_n2.shape[1]*C_n2.shape[2], C_n2.shape[3]*C_n2.shape[4]*C_n2.shape[5])
        C_n3 = C_n3.reshape(C_n3.shape[0]*C_n3.shape[1]*C_n3.shape[2], C_n3.shape[3]*C_n3.shape[4]*C_n3.shape[5])
        C_n4 = C_n4.reshape(C_n4.shape[0]*C_n4.shape[1]*C_n4.shape[2], C_n4.shape[3]*C_n4.shape[4]*C_n4.shape[5])
    

        # update the corner tensors the updated corner tensors (orignal order)
        #Cs = Projs_b @ C_ns @ Projs_s

        #print("shape of C_n1:", C_n1.shape)
 
        self.C1 = self.Pl1 @ C_n1 @ self.Pu1
        self.C2 = self.Pu2 @ C_n2 @ self.Pr2
        # sym opt: C3 is derived exactly from C1 by _derive_sym_env(); skip when sym.
        if not self.use_diag_refl_sym:
            self.C3 = self.Pr3 @ C_n3 @ self.Pd3
        self.C4 = self.Pd4 @ C_n4 @ self.Pl4


        idx_C1 = torch.argmax(self.C1.abs())
        #select out the maximum element
        max_C1 = self.C1.flatten()[idx_C1].item()
        self.C1 = self.C1 / max_C1

        #same for C2, C3, C4
        idx_C2 = torch.argmax(self.C2.abs())
        max_C2 = self.C2.flatten()[idx_C2].item()
        self.C2 = self.C2 / max_C2
        if not self.use_diag_refl_sym:
            idx_C3 = torch.argmax(self.C3.abs())
            max_C3 = self.C3.flatten()[idx_C3].item()
            self.C3 = self.C3 / max_C3
        idx_C4 = torch.argmax(self.C4.abs())
        max_C4 = self.C4.flatten()[idx_C4].item()
        self.C4 = self.C4 / max_C4




        # reshape projectors to match the shape of Ts
        #Projs_s = Projs_s.reshape(4, chi, D, D, chi)
        # truncate to the minimum of C_n shape and chi
        chi_o = min(self.C1.shape[0], self.chi)
        #print(f"Truncating to chi = {chi}")
        #print("self.C1 shape:", self.C1.shape)
        #print(f"pr2 shape before reshape: {self.Pr2.shape}")
        #print(f"shape of T1: {self.T1.shape}")
        #reshaping should be fixed later could be completely avoided

        #use chi+p for building CT environment for projectors
        #chi = chi_o + self.oversampling_p
        #the chi leg of the projector
        chi_Ps  = self.Pr2.shape[1]
        chi_Pb  = self.Pr3.shape[0]

        if not self.use_diag_refl_sym:
            self.Pr2 = self.Pr2.reshape(C_n1_leg0, self.A.shape[3], self.A.shape[3], chi_Ps)
            self.Pd3 = self.Pd3.reshape(C_n1_leg0, self.A.shape[2], self.A.shape[2], chi_Ps)
        self.Pl4 = self.Pl4.reshape(C_n1_leg0, self.A.shape[1], self.A.shape[1], chi_Ps)
        self.Pu1 = self.Pu1.reshape(C_n1_leg0, self.A.shape[4], self.A.shape[4], chi_Ps)

        if not self.use_diag_refl_sym:
            self.Pr3 = self.Pr3.reshape(chi_Pb, C_n1_leg0, self.A.shape[1], self.A.shape[1])
            self.Pd4 = self.Pd4.reshape(chi_Pb, C_n1_leg0, self.A.shape[4], self.A.shape[4])
        self.Pl1 = self.Pl1.reshape(chi_Pb, C_n1_leg0, self.A.shape[3], self.A.shape[3])
        self.Pu2 = self.Pu2.reshape(chi_Pb, C_n1_leg0, self.A.shape[2], self.A.shape[2])


        # update the edge tensors
        _absorb = absorb_T_QR_dl_chunk_v2 if self.use_T_einsum else absorb_T_QR_dl

        self.T1 = _absorb(self.A.permute(0,4,1,2,3), self.T1, self.Pu1, self.Pu2) #ruld
        # sym opt: T2/T3 are derived from T1/T4 by _derive_sym_env(); skip when sym.
        if not self.use_diag_refl_sym:
            self.T2 = _absorb(self.A.permute(0,3,4,1,2), self.T2, self.Pr2, self.Pr3) #drul
            self.T3 = _absorb(self.A.permute(0,2,3,4,1), self.T3, self.Pd3, self.Pd4) #ldru
        self.T4 = _absorb(self.A, self.T4, self.Pl4, self.Pl1)


        #renormalize the edge tensors to have maximum element 1
        self.T1 = self.T1 / self.T1.abs().amax(dim=(0, 1, 2, 3), keepdim=True)
        if not self.use_diag_refl_sym:
            self.T2 = self.T2 / self.T2.abs().amax(dim=(0, 1, 2, 3), keepdim=True)
            self.T3 = self.T3 / self.T3.abs().amax(dim=(0, 1, 2, 3), keepdim=True)
        self.T4 = self.T4 / self.T4.abs().amax(dim=(0, 1, 2, 3), keepdim=True)



        

    
    def renormalisation_functional(self, Cs, Ts, chi, Xs, Ys, projector_method=None):
        '''
        Functional version of the renormalization step for checkpointing.
        This function is used to enable checkpointing in the CTMRG iterations.
        Parameters:

            chi: bond dimension
            A: bulk tensor
            Cs: list of corner tensors, each with shape (bond_dim, bond_dim), {C1, C2, C3, C4}
            Ts: list of edge tensors, each with shape (bond_dim, bond_dim), {T1, T2, T3, T4}
        Returns:
            updated environment tensors
        '''

        # unpack the corner and edge tensors
        C1, C2, C3, C4 = Cs
        T1, T2, T3, T4 = Ts

        vprint(f"projector method in functional renormalisation: {projector_method}")
        
        # get the Projector to update the environment tensors (batched operation)
        C_n1, C_n2, C_n3, C_n4, Xs, Ys, Projs_s, Projs_b = self.get_Projector_ckpt(chi,Cs,Ts,Xs,Ys, projector_method=projector_method)

        Pr2, Pd3, Pl4, Pu1 = Projs_s
        Pr3, Pd4, Pl1, Pu2 = Projs_b

        C_n1_leg0 = C_n1.shape[0]
        C_n2_leg0 = C_n2.shape[0]
        C_n3_leg0 = C_n3.shape[0]
        C_n4_leg0 = C_n4.shape[0]
        C_n1 = C_n1.reshape(C_n1.shape[0]*C_n1.shape[1]*C_n1.shape[2], C_n1.shape[3]*C_n1.shape[4]*C_n1.shape[5])
        C_n2 = C_n2.reshape(C_n2.shape[0]*C_n2.shape[1]*C_n2.shape[2], C_n2.shape[3]*C_n2.shape[4]*C_n2.shape[5])
        C_n3 = C_n3.reshape(C_n3.shape[0]*C_n3.shape[1]*C_n3.shape[2], C_n3.shape[3]*C_n3.shape[4]*C_n3.shape[5])
        C_n4 = C_n4.reshape(C_n4.shape[0]*C_n4.shape[1]*C_n4.shape[2], C_n4.shape[3]*C_n4.shape[4]*C_n4.shape[5])

        C1 = Pl1 @ C_n1 @ Pu1
        C2 = Pu2 @ C_n2 @ Pr2
        # sym opt: C3 is derived from C1 by _derive_sym_env(); pass input C3 when sym.
        if not self.use_diag_refl_sym:
            C3 = Pr3 @ C_n3 @ Pd3
        C4 = Pd4 @ C_n4 @ Pl4


        # renormalize the corner tensors to have maximum element 1
        idx_C1 = torch.argmax(C1.abs())
        #select out the maximum element
        max_C1 = C1.flatten()[idx_C1].item()
        C1 = C1 / max_C1

        #same for C2, C3, C4
        idx_C2 = torch.argmax(C2.abs())
        max_C2 = C2.flatten()[idx_C2].item()
        C2 = C2 / max_C2
        if not self.use_diag_refl_sym:
            idx_C3 = torch.argmax(C3.abs())
            max_C3 = C3.flatten()[idx_C3].item()
            C3 = C3 / max_C3
        idx_C4 = torch.argmax(C4.abs())
        max_C4 = C4.flatten()[idx_C4].item()
        C4 = C4 / max_C4


        # reshape projectors to match the shape of Ts
        chi = min(C1.shape[0], self.chi)
        chi_Ps  = Pr2.shape[1]
        chi_Pb  = Pr3.shape[0]

        if not self.use_diag_refl_sym:
            Pr2 = Pr2.reshape(C_n1_leg0, self.A.shape[3], self.A.shape[3], chi_Ps)
            Pd3 = Pd3.reshape(C_n1_leg0, self.A.shape[2], self.A.shape[2], chi_Ps)
        Pl4 = Pl4.reshape(C_n1_leg0, self.A.shape[1], self.A.shape[1], chi_Ps)
        Pu1 = Pu1.reshape(C_n1_leg0, self.A.shape[4], self.A.shape[4], chi_Ps)

        if not self.use_diag_refl_sym:
            Pr3 = Pr3.reshape(chi_Pb, C_n1_leg0, self.A.shape[1], self.A.shape[1])
            Pd4 = Pd4.reshape(chi_Pb, C_n1_leg0, self.A.shape[4], self.A.shape[4])
        Pl1 = Pl1.reshape(chi_Pb, C_n1_leg0, self.A.shape[3], self.A.shape[3])
        Pu2 = Pu2.reshape(chi_Pb, C_n1_leg0, self.A.shape[2], self.A.shape[2])

        # update the edge tensors
        _absorb = absorb_T_QR_dl_chunk_v2 if self.use_T_einsum else absorb_T_QR_dl

        print (f"shape of T1 before absorb:", T1.shape)
        print (f"shape of Pu1:", Pu1.shape)
        print (f"shape of Pu2:", Pu2.shape)

        T1 = _absorb(self.A.permute(0,4,1,2,3), T1, Pu1, Pu2) #ruld
        # sym opt: T2/T3 are derived from T1/T4 by _derive_sym_env(); skip when sym.
        if not self.use_diag_refl_sym:
            T2 = _absorb(self.A.permute(0,3,4,1,2), T2, Pr2, Pr3) #drul
            T3 = _absorb(self.A.permute(0,2,3,4,1), T3, Pd3, Pd4) #ldru
        T4 = _absorb(self.A, T4, Pl4, Pl1)

        # renormalize the edge tensors to have maximum element 1
        T1 = T1 / T1.abs().amax(dim=(0, 1, 2, 3), keepdim=True)
        if not self.use_diag_refl_sym:
            T2 = T2 / T2.abs().amax(dim=(0, 1, 2, 3), keepdim=True)
            T3 = T3 / T3.abs().amax(dim=(0, 1, 2, 3), keepdim=True)
        T4 = T4 / T4.abs().amax(dim=(0, 1, 2, 3), keepdim=True)


        return [C1, C2, C3, C4], [T1, T2, T3, T4], Xs, Ys




    # single iteration for checkpointing
    def _renorm_step_for_ckpt(self, method_id_t: torch.Tensor, *tensors):
        """
        receives: method_id_t (0-dim tensor), then 16 tensors:
        C1..C4, T1..T4, Xr..Xu, Yr..Yu
        returns: 16 tensors (flat tuple).
        """

        (C1, C2, C3, C4,
        T1, T2, T3, T4,
        Xr, Xd, Xl, Xu,
        Yr, Yd, Yl, Yu) = tensors

        Cs = (C1, C2, C3, C4)
        Ts = (T1, T2, T3, T4)
        Xs = (Xr, Xd, Xl, Xu)
        Ys = (Yr, Yd, Yl, Yu)

        method = self._id2method(int(method_id_t.item()))


        # IMPORTANT: renormalisation_functional must be side-effect free!
        newCs, newTs, newXs, newYs = self.renormalisation_functional(
            Cs, Ts, self.chi, Xs, Ys, projector_method=method
        )

        return (*newCs, *newTs, *newXs, *newYs)


    ############ Main CTMRG loop ############

    def run(self, chi, D, max_iter=50, tol=1e-6):

        """
        Run the CTMRG algorithm to update the environment tensors.

        Parameters:
            chi: bond dimension
            D: physical dimension of the tensor network state
            max_iter: maximum number of iterations
            tol: tolerance for convergence

        Returns:
            updated environment tensors
        """
        # Initialize the environment tensors
        if self.Cs is None or self.Ts is None:
            vprint("Initializing environment tensors...")
            #self.init_env_batched()
            self.init_random_braket_CT_generic()
            self.Cs = [self.C1, self.C2, self.C3, self.C4]
            self.Ts = [self.T1, self.T2, self.T3, self.T4]
        else:
            vprint("Using provided environment tensors...")

        max_iter = self.ctm_max_iter
        
        start_time = time.time()

        ck_projector_method = self.projector_method
        #for j in range(1):
        #    self.projector_method = 'nystrom_iter_faster'
        #    vprint(f"CTMRG warmup iteration {j+1}/1 with SVD projector...")
        #    self.renormalisation(chi)
            #self.renormalisation_sweep(chi)
        if ck_projector_method == 'nystrom_recycle_fast':
            #switch to nystrom_iter_faster for first iterations
            self.projector_method = 'nystrom_iter_faster'
        else:
            self.projector_method = ck_projector_method

        #self.Cs = [self.C1, self.C2, self.C3, self.C4]
        #self.Ts = [self.T1, self.T2, self.T3, self.T4]

        for i in range(max_iter):


            if self.use_checkpoint:
                Cs_prev = [self.C1, self.C2, self.C3, self.C4]
                Ts_prev = [self.T1, self.T2, self.T3, self.T4]
                self.Cs_prev = Cs_prev
                self.Ts_prev = Ts_prev

                Xs_prev = [self.Xr, self.Xd, self.Xl, self.Xu]
                Ys_prev = [self.Yr, self.Yd, self.Yl, self.Yu]

                # freeze method choice for THIS iteration
                method_id_t = torch.tensor(
                    _METHOD2ID[self.projector_method],
                    device=self.A.device,
                    dtype=torch.int64
                )

                vprint(f" method id tensor: {method_id_t}")

                CTXYs_flat = (*self.Cs, *self.Ts, *Xs_prev, *Ys_prev)

                out = checkpoint(
                    self._renorm_step_for_ckpt,
                    method_id_t, *CTXYs_flat,
                    use_reentrant=False,   # recommended in newer PyTorch
                    preserve_rng_state=True
                )

                (C1, C2, C3, C4,
                T1, T2, T3, T4,
                Xr, Xd, Xl, Xu,
                Yr, Yd, Yl, Yu) = out

                self.C1, self.C2, self.C3, self.C4 = C1, C2, C3, C4
                self.T1, self.T2, self.T3, self.T4 = T1, T2, T3, T4
                self.Xr, self.Xd, self.Xl, self.Xu = Xr, Xd, Xl, Xu
                self.Yr, self.Yd, self.Yl, self.Yu = Yr, Yd, Yl, Yu

                if self.use_diag_refl_sym:
                    self._derive_sym_env()

                self.Cs = [self.C1, self.C2, self.C3, self.C4]
                self.Ts = [self.T1, self.T2, self.T3, self.T4]


            else:
                #storing the self.Cs and self.Ts to the file from previous iteration
                Cs_prev = [self.C1, self.C2, self.C3, self.C4]
                Ts_prev = [self.T1, self.T2, self.T3, self.T4]

                self.Cs_prev = Cs_prev
                self.Ts_prev = Ts_prev

                #fetching previous subspace X and Y for nystrom_iter method
                Xs_prev = [self.Xr, self.Xd, self.Xl, self.Xu]
                Ys_prev = [self.Yr, self.Yd, self.Yl, self.Yu]

                #based on the convergence of X and Y we can decide to reuse them or not by checking the norm difference
                #if not converged projector method is nystrom_iter_faster
                #otherwise we can use nystrom_recycle_fast



                # Standard renormalization without checkpointing
                self.renormalisation(chi)
                #self.renormalisation_sweep(chi)

                if self.use_diag_refl_sym:
                    self._derive_sym_env()


            # Check for subspace convergence and decide on projector method for next iteration
            if ck_projector_method == 'nystrom_recycle_fast':
                try:
                    #checking convergence of X and Y subspaces
                    #measure the principle angle between the subspaces spanned by the columns of Xs_new and Xs
                    with torch.no_grad():

                        
                        Xs_new = [self.Xr, self.Xd, self.Xl, self.Xu]
                        Ys_new = [self.Yr, self.Yd, self.Yl, self.Yu]
                        Xs = Xs_prev
                        Ys = Ys_prev
                        
                        chi_int = int(chi)
                        
                        #track time needed for subspace convergence check

                        start_subspace = time.time()

                        # all stays on GPU, only convert to Python floats for printing
                        affinities_X_t = [truncated_subspace_affinity(Xs_new_i, X_i, chi_int)
                                        for Xs_new_i, X_i in zip(Xs_new, Xs)]
                        affinities_Y_t = [truncated_subspace_affinity(Ys_new_i.T, Y_i.T, chi_int)
                                        for Ys_new_i, Y_i in zip(Ys_new, Ys)]

                        affinities_X = [a.item() for a in affinities_X_t]
                        affinities_Y = [a.item() for a in affinities_Y_t]

                        vprint(f"Subspace affinities for Xs: {[f'{affinities_X[i]-1:.6e}' for i in range(4)]}")
                        vprint(f"Subspace affinities for Ys: {[f'{affinities_Y[i]-1:.6e}' for i in range(4)]}")
                        max_X_diff = max([abs(affinities_X[i]-1) for i in range(4)])
                        max_Y_diff = max([abs(affinities_Y[i]-1) for i in range(4)])
                        subspace_tol = self.subspace_tol
                        if max_X_diff < subspace_tol and max_Y_diff < subspace_tol and self.n_ctm_step > 2:
                            vprint(f"Subspace converged, reusing X and Y for next iteration, projector_method: {self.projector_method}")
                            self.projector_method = 'nystrom_recycle_fast'

                        else:
                            vprint(f"Subspace not converged, switching to nystrom_iter_faster for next iteration, projector_method: {self.projector_method}")
                        
                        end_subspace = time.time()
                        vprint(f"time for checking the subspace:{end_subspace - start_subspace}")
                except Exception as error:

                    vprint(f"Error in subspace convergence check: {error}")
                    
                



                self.n_ctm_step += 1
            
                    
                    


            try:
                # Check for convergence
                diff_C1 = torch.norm(self.C1 - Cs_prev[0]).item()
                diff_C2 = torch.norm(self.C2 - Cs_prev[1]).item()
                diff_C3 = torch.norm(self.C3 - Cs_prev[2]).item()
                diff_C4 = torch.norm(self.C4 - Cs_prev[3]).item()
                diff_T1 = torch.norm(self.T1 - Ts_prev[0]).item()
                diff_T2 = torch.norm(self.T2 - Ts_prev[1]).item()
                diff_T3 = torch.norm(self.T3 - Ts_prev[2]).item()
                diff_T4 = torch.norm(self.T4 - Ts_prev[3]).item()
                max_C_diff = max(diff_C1, diff_C2, diff_C3, diff_C4)
                max_T_diff = max(diff_T1, diff_T2, diff_T3, diff_T4)
                vprint(f"Iteration {i+1}: Max corner diff = {max_C_diff:.6e}, Max edge diff = {max_T_diff:.6e}")
                if max_C_diff < tol and max_T_diff < tol:
                    vprint(f"CTMRG converged after {i+1} iterations.")
                    break
            
            except Exception as error:

                vprint(f"Error in convergence check: {error}")

                


        end_time = time.time()

        vprint(f"Time taken to run CTMRG iterations: {end_time - start_time:.4f} seconds")

        

        #storing the final environment tensors in self.Cs and self.Ts
        self.Cs = [self.C1, self.C2, self.C3, self.C4]
        self.Ts = [self.T1, self.T2, self.T3, self.T4]


        #storing subspace rangefinder X and Y for nystrom_iter method
        self.Xs = [self.Xr, self.Xd, self.Xl, self.Xu]
        self.Ys = [self.Yr, self.Yd, self.Yl, self.Yu]



        #check the reflection symmetry of the bulk tensor A
    


        return self.Cs , self.Ts, self.Xs, self.Ys



    def CTM_iter_fxpt(self, chi, D, max_iter=50, tol=1e-16):

        """
        Run the CTMRG algorithm to update the environment tensors.

        Parameters:
            chi: bond dimension
            D: physical dimension of the tensor network state
            max_iter: maximum number of iterations
            tol: tolerance for convergence

        Returns:
            updated environment tensors
        """
        # Initialize the environment tensors
        if self.Cs is None or self.Ts is None:
            vprint("Initializing environment tensors...")
            #self.init_env_batched()
            self.init_random_braket_CT_generic()
        else:
            vprint("Using provided environment tensors...")

        max_iter = self.ctm_max_iter
        
        start_time = time.time()

        ck_projector_method = self.projector_method
        j = 0
        '''
        if max_iter > 1:
            #initial warmup with svd to grow the environment
            for j in range(1):
                #with torch.no_grad():
                self.projector_method = 'svd'
                self.renormalisation(chi)
                vprint(f"CTMRG warmup iteration {j+1}/1 with SVD projector...")
        '''

        for i in range(max_iter-j):
            self.projector_method = ck_projector_method
            if self.use_checkpoint:
                # Use checkpointing to save memory
                vprint(f"CTMRG iteration {i+1}/{max_iter} with checkpointing...")
                CTs_flat = tuple(self.Cs + self.Ts)
                Cs, Ts = torch.utils.checkpoint.checkpoint(self._renorm_step_for_ckpt, *CTs_flat)
                self.C1, self.C2, self.C3, self.C4 = Cs
                self.T1, self.T2, self.T3, self.T4 = Ts
                self.Cs = [self.C1, self.C2, self.C3, self.C4]
                self.Ts = [self.T1, self.T2, self.T3, self.T4]
            else:
                #storing the self.Cs and self.Ts to the file from previous iteration
                Cs_prev = [self.C1, self.C2, self.C3, self.C4]
                Ts_prev = [self.T1, self.T2, self.T3, self.T4]
                vprint(f"CTMRG fxpt iteration {i+1}/{max_iter} without checkpointing...")

                # Standard renormalization without checkpointing
                self.renormalisation(chi)

                if self.use_diag_refl_sym:
                    self._derive_sym_env()



            
            # Check for convergence
            diff_C1 = torch.norm(self.C1 - Cs_prev[0]).item()
            diff_C2 = torch.norm(self.C2 - Cs_prev[1]).item()
            diff_C3 = torch.norm(self.C3 - Cs_prev[2]).item()
            diff_C4 = torch.norm(self.C4 - Cs_prev[3]).item()
            diff_T1 = torch.norm(self.T1 - Ts_prev[0]).item()
            diff_T2 = torch.norm(self.T2 - Ts_prev[1]).item()
            diff_T3 = torch.norm(self.T3 - Ts_prev[2]).item()
            diff_T4 = torch.norm(self.T4 - Ts_prev[3]).item()
            max_C_diff = max(diff_C1, diff_C2, diff_C3, diff_C4)
            max_T_diff = max(diff_T1, diff_T2, diff_T3, diff_T4)
            vprint(f"Iteration {i+1}: Max corner diff = {max_C_diff:.6e}, Max edge diff = {max_T_diff:.6e}")
            if max_C_diff < tol and max_T_diff < tol:
                vprint(f"CTMRG converged after {i+1} iterations.")
                break


                


        end_time = time.time()

        vprint(f"Time taken to run CTMRG iterations: {end_time - start_time:.4f} seconds")

        

        #storing the final environment tensors in self.Cs and self.Ts
        self.Cs = [self.C1, self.C2, self.C3, self.C4]
        self.Ts = [self.T1, self.T2, self.T3, self.T4]
        
        #storing subspace rangefinder X and Y for nystrom_iter method
        self.Xs = [self.Xr, self.Xd, self.Xl, self.Xu]
        self.Ys = [self.Yr, self.Yd, self.Yl, self.Yu]


        #check the reflection symmetry of the bulk tensor A

        return self.Cs , self.Ts , self.Xs, self.Ys




# Example usage:
# Example usage:
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    lattice = None  # Define your lattice structure here
    chi = 60  # Bond dimension
    D = 4  # Physical dimension of the tensor network state

    #initialize a random tensor A
    torch.manual_seed(20)  # For reproducibility
    A = torch.randn((2, D, D, D, D), device=device, dtype=torch.float64)  # Example tensor

    #load from file
    A_init = torch.load('tri_heis_unif_D4X80.pt', map_location=device)
    #A = torch.load('final_J1J2_D5chi200.pt')

    print(f"shape of A",A.shape)


    with torch.no_grad():
        A = A_init.permute(0,2,3,4,1).contiguous()  # Change to uldr order

    projector_method = 'svd'  # Choose the projector method: 'svd', 'nystrom', 'nystrom_recycle', 'svd_corner'
    

    from ipeps_io import load_from_pepstorch_json_dense

    #
    #a= torch.asarray(load_from_pepstorch_json_dense("j1j2_ipeps_states/single-site_pg-C4v-A1/j20.0/state_1s_A1_j20.0_D5_chi_opt200.json"))
    #A = a.to(device, dtype=torch.float64)  # Move to the appropriate device and dtype
    #a= torch.asarray(load_from_pepstorch_json_dense("j1j2_ipeps_states/single-site_pg-C4v-A1/j20.5/state_1s_A1_j20.5_D5_chi_opt100.json"))


    #load from file
    #checkpoint = torch.load("optimized_state_D5_chi25_svd.pt")
    


    #make A symmetric C4v
    #A = make_c4v_symm_A1(A)

    a0 = A.requires_grad_(True)  # Enable gradient computation for optimization

    #ctm = CTM( chi, A, D)
    #Cs, Ts, As = ctm.run(chi, D)

    #evaluate observables
    #e, m = observables(As, Cs, Ts)
    #print("Energy:", e.item()*2)
    #agnetization:", m)

    # optimization with backpropagation on e to update A
    #e.backward()
    # update A with LBFGS optimizer
    def obj(A, chi, D, projector_method):

        #A = make_c4v_symm_A1(A)  # Ensure A is symmetric C4v
        #vertical symmetry
        #A = (A+ A.permute(0, 3, 2, 1, 4)) / 2
        #horizontal symmetry
        #A = (A + A.permute(0, 1, 4, 3, 2)) / 2
        with torch.no_grad():
            s = A.abs().amax()
            if s > 0:
                A /= s

        ctm = CTM(chi, A, D, projector_method=projector_method,oversampling_p=5, ctm_max_iter=20, use_checkpoint=True)  # Initialize CTM with the symmetric A tensor
        # Initial run without gradient
    
            
        Cs , Ts, Xs, Ys  = ctm.run(chi, D, tol=1e-14)  # Run CTMRG to get environment tensors

        # reshape each T: (..., a, b) -> (..., a*b)
        #Ts = [T.reshape(*T.shape[:-2], -1) for T in Ts]


        for i in range(1, 4):
                print(f"Difference between C{i+1} and C1:", torch.norm(Cs[i] - Cs[0]).item())
                print(f"Difference between T{i+1} and T1:", torch.norm(Ts[i] - Ts[0]).item())

        if ctm.use_diag_refl_sym:
            print("diagonal reflection symmetry check (diagnostic):")
            print("Difference between C2 and C2.T:", torch.norm(Cs[1] - Cs[1].T).item())
            print("Difference between C3.T and C1:", torch.norm(Cs[3].T - Cs[0]).item())
            print("Difference between T2[i,j,d,d*] and T1[j,i,d,d*]:", torch.norm(Ts[2].permute(1, 0, 2, 3) - Ts[0].permute(1, 0, 2, 3)).item())
            print("Difference between T4[i,j,d,d*] and T3[j,i,d,d*]:", torch.norm(Ts[4].permute(1, 0, 2, 3) - Ts[2].permute(1, 0, 2, 3)).item())

        #e, m = observables_2x2(A, Cs, Ts)
        e, m = observables_tri_Heisenberg(A,Cs,Ts)
        #e, m = observablesJ1J2(A, Cs, Ts, 1.0, 1)


        J1 = 1.0  # Example coupling constant for J1
        J2 = 1.0

        print("first 10 diagonal elements of C1:", Cs[0].abs().diag().sort()[:10])

        #plot_C(Cs)  # Plot the corner tensors

        
        #e,m = observablesJ1J2(A,C,T,J1,J2)
        return e

    def obj2( a,chi, Crecycle=None, Trecycle=None):
        """Objective function: CTMRG + observables"""
        #a = make_c4v_symm_A1(a)
        a = a / abs(a).max()

        # Call CTMRG, recycling tensors if provided
        C, T = ctmrg_dl(a, Crecycle, Trecycle, chi, ctm_max_iter=25,init_ctm_iter=2, callback=None)

        # Detach recycled tensors to avoid gradient tracking
        #self.Crecycle, self.Trecycle = C.detach(), T.detach()
        C1 = C2 = C3 = C4 = C
        T1 = T2 = T3 = T4 = T
        Cs = [C1, C2, C3, C4]
        Ts = [T1, T2, T3, T4]
        As = [A]

        #create batched A tensor with rotations
        for i in range(3):
            #rotate last element of As by 90 degrees
            As.append(rot_90(As[-1]))

        
        As = torch.stack(As, dim=0)  # shape: (4, bond_dim, bond_dim, bond_dim, bond_dim)

        #reoder As to [A1, A2, A3, A4] properly
        reversed_order = [0,3,2,1]
        As = As[reversed_order] # uldr, ruld, drul, ldru
        
        Cs = torch.stack(Cs, dim=0)  # shape: (4, bond_dim, bond_dim)
        Ts = torch.stack(Ts, dim=0)  # shape: (4, bond_dim, bond_dim, bond_dim, bond_dim)


        # Compute observables (e.g., energy, magnetization)
        #e, m = observables(As, Cs, Ts)
        #benchmarking J1J2 model
        e, m = observablesJ1J2(a, C, T, 1.0, 0.0)
       
        return e, m, C, T



    #A = checkpoint['optimized_tensor']
    #D = 5 # D from the checkpoint


    #A = make_c4v_symm_A1(A)
    A = torch.nn.Parameter(A)  # ✅ Leaf tensor with gradient

    optimizer = torch.optim.LBFGS([A], lr=0.2, max_iter=0, tolerance_grad=1e-5, tolerance_change=1e-9, history_size=800)
    #optimizer.load_state_dict(checkpoint)

    def closure():
        optimizer.zero_grad()
        e = obj(A, chi, D, 'nystrom_recycle_fast')  # Ensure this uses A, not a detached copy
        #e, m, C, T = obj2(A, chi)  # Call the objective function with A
        print("Energy:", e.item()*3)
        #with torch.autograd.set_detect_anomaly(True):
        e.backward()

        print("if A requires grad:", A.requires_grad)
        print("Energy:", e.item()*3)
        print("Grad norm:", A.grad.norm().item())
        print("A max:", A.abs().max().item())
        #test C4v symmetry of A
        testc4vsym(A)
        return e

    optimizer.step(closure)

    #saving optimized state form optimizer with (D, chi) used
    #torch.save(optimizer.state_dict(), 'optimized_state_D{}_chi{}_{}_1.pt'.format(D, chi, projector_method))
    ckpt = {
    "A": A.detach().cpu(),                 # the actual tensor values
    "optimizer": optimizer.state_dict(),   # LBFGS internal state

}
    #torch.save(ckpt, "ckpt_lbfg_iter300_initrand_nystrom.pt")










        
