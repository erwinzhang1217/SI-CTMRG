import torch
from torch import einsum
from utils import device, vprint
from QRCTM import enlarged_C_QR
import time
from torch.utils.checkpoint import checkpoint

try:
    from omeinsum import OMEinsum
    OMEINSUM_AVAILABLE = True
except ImportError:
    OMEinsum = None
    OMEINSUM_AVAILABLE = False 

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

#defining chunked version of rho_2x1 for OOM problem
def chunked_einsum_rho(rho, a,T, chunk_axis, chunk_size):
    # rho: [i0, i1, ..., chunk_dim, ..., in]
    # a_conj: similarly with matching chunked index
    #chunks = []
    accumulator = None
    for i in range(0, rho.shape[chunk_axis], chunk_size):
        sl = slice(i, i + chunk_size)
        #Cn_chunk = torch.index_select(rho, chunk_axis, torch.arange(i, min(i+chunk_size, rho.shape[chunk_axis]), device=rho.device))
        rho_chunk = rho[sl,...]
        slices_T = [slice(None)] * T.ndim
        slices_T[1] = slice(i, i + chunk_size)
        T_chunk = T[tuple(slices_T)]
        #a_chunk  = torch.index_select(a_conj, chunk_axis, torch.arange(i, min(i+chunk_size, a_conj.shape[chunk_axis]), device=a_conj.device))
        #rho_chunk = einsum(rho_chunk,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
        vprint(T_chunk.shape)
        #rho_chunk =  einsum(rho_chunk, (0,1,2,3,4,5), a, (6,4,2,7,8), (0,1,3,5,6,7,8))  
        rho_chunk = einsum(rho_chunk, (0,1,3,5,6,7,8), a.conj(), (9,5,3,10,11), (0,1,6,7,8,10,11,9))
        partial = einsum(rho_chunk, (0,1,6,7,8,10,11,9), T_chunk, (12,0,7,10), (12,1,8,11,6,9))
        if accumulator is None:
            accumulator = partial
        else:
            accumulator += partial  # or use .add_() for in-place

        #chunks.append(partial)

    return accumulator #torch.cat(chunks, dim=0)  # Adjust output dimension accordingly






#vertical bond evaluation
def rho_2x1_v(A,Cs,Ts):
    r"""
    Build reduced density matrix of nearest-neighbours
    
        i) C1--1 1(0)--T1--2(1) = C1--T1--1
           0          3(2)      0  2

        ii) C1--T1--1 1(0)--C2   = C1--T1-----C2
            0   2           |      0   2   3--T2
                      4(2)--T2                1 
                          3(1)
        
        Reshape auxiliary indices of T's and append a, a*, and last T
        
        iii) C2----------T2-----------------1
             |           |----\
             |           4     5
             |           4(1)  5(1)                  C--T-------0
             T1--2 2(2)--a[6(0)]------------8(4)   = T--A[4,5]==2,3
             | \-3 3(2)--|-----a*[9(0)]-----11(4)    C--T-------1
             |           7(3)  10(2)
             |           7(2)  10(3)
             C1-0 0(1)---T4-----------------12(0)
             
        iv) C--T-------0   0(1)--T-------C
            T--A[4,5]==2,3 2,3===A[6,7]--T = rho_4,6;5,7
            C--T-------1   1(0)--T-------C
    """
    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts

    rho11=einsum(C1,(0,1),T1,(1,2,3),(0,2,3))
    rho22=einsum(C2,(0,1),T2,(1,2,3),(0,2,3))
    rho_12=einsum(rho11,(0,1,2),rho22,(1,3,4),(0,3,2,4)) #_12 denote the index of the corner tensor in the rho

    rho33=einsum(C3,(0,1),T3,(1,2,3),(0,2,3))
    rho44=einsum(C4,(0,1),T4,(1,2,3),(0,2,3))
    rho_34=einsum(rho33,(0,1,2),rho44,(1,3,4),(0,3,2,4))

    # a {ruld} A2
    a = A.permute(0,4,1,2,3)  # rotate A to ruld

    rho_12=rho_12.reshape([C1.shape[0],]*2+[a.shape[1],]*4)
    rho_12=einsum(rho_12,(0,1,2,3,4,5),a,(6,4,2,7,8),a.conj(),(9,5,3,10,11),T4.reshape([C2.shape[0],]*2+[a.shape[1],]*2),(12,0,7,10),(12,1,8,11,6,9))
    # a {ldru} A4
    a = A.permute(0,2,3,4,1)  # rotate A to ldru
    rho_34=rho_34.reshape([C3.shape[0],]*2+[a.shape[1],]*4)
    rho_34=einsum(rho_34,(0,1,2,3,4,5),a,(6,4,2,7,8),a.conj(),(9,5,3,10,11),T2.reshape([C4.shape[0],]*2+[a.shape[1],]*2),(12,0,7,10),(12,1,8,11,6,9))


    rho=einsum(rho_12,(0,1,2,3,4,5),rho_34,(1,0,2,3,6,7),(4,6,5,7))
    
    # symmetrize and normalize
    rho= rho.reshape([a.shape[0]**2,]*2)
    rho= rho+rho.transpose(1,0) #braket symmetry
    rho= (rho/rho.trace()).reshape([a.shape[0]]*4)
    
    return rho


#horizontal bond evaluation
def rho_1x2_h(A,Cs,Ts):
    r"""
    Build reduced density matrix of nearest-neighbours
    
        i) C1--1 1(0)--T1--2(1) = C1--T1--1
           0          3(2)      0  2

        ii) C1--T1--1 1(0)--C2   = C1--T1-----C2
            0   2           |      0   2   3--T2
                      4(2)--T2                1 
                          3(1)
        
        Reshape auxiliary indices of T's and append a, a*, and last T
        
        iii) C2----------T2-----------------1
             |           |----\
             |           4     5
             |           4(1)  5(1)                  C--T-------0
             T1--2 2(2)--a[6(0)]------------8(4)   = T--A[4,5]==2,3
             | \-3 3(2)--|-----a*[9(0)]-----11(4)    C--T-------1
             |           7(3)  10(2)
             |           7(2)  10(3)
             C1-0 0(1)---T4-----------------12(0)
             
        iv) C--T-------0   0(1)--T-------C
            T--A[4,5]==2,3 2,3===A[6,7]--T = rho_4,6;5,7
            C--T-------1   1(0)--T-------C
    """

    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts


    rho44=einsum(C4,(0,1),T4,(1,2,3),(0,2,3))
    rho11=einsum(C1,(0,1),T1,(1,2,3),(0,2,3))
    rho_41=einsum(rho44,(0,1,2),rho11,(1,3,4),(0,3,2,4)) #_12 denote the index of the corner tensor in the rho

    rho22=einsum(C2,(0,1),T2,(1,2,3),(0,2,3))
    rho33=einsum(C3,(0,1),T3,(1,2,3),(0,2,3))
    rho_23=einsum(rho22,(0,1,2),rho33,(1,3,4),(0,3,2,4))
    
    # a {uldr} 
    a = A
    rho_41=rho_41.reshape([C4.shape[0],]*2+[a.shape[1],]*4)
    rho_41=einsum(rho_41,(0,1,2,3,4,5),a,(6,4,2,7,8),a.conj(),(9,5,3,10,11),T4.reshape([C1.shape[0],]*2+[a.shape[1],]*2),(12,0,7,10),(12,1,8,11,6,9))
    # a {drul}
    a = A.permute(0,3,4,1,2)  # rotate A to drul
    rho_23=rho_23.reshape([C2.shape[0],]*2+[a.shape[1],]*4)
    rho_23=einsum(rho_23,(0,1,2,3,4,5),a,(6,4,2,7,8),a.conj(),(9,5,3,10,11),T2.reshape([C3.shape[0],]*2+[a.shape[1],]*2),(12,0,7,10),(12,1,8,11,6,9))


    rho=einsum(rho_41,(0,1,2,3,4,5),rho_23,(1,0,2,3,6,7),(4,6,5,7))
    
    # symmetrize and normalize
    rho= rho.reshape([a.shape[0]**2,]*2)
    rho= rho+rho.transpose(1,0) #braket symmetry
    rho= (rho/rho.trace()).reshape([a.shape[0]]*4)
    
    return rho

#genralized 2x1 reduced density matrix for both horizontal and vertical bonds
def rho_2x1s(As,Cs,Ts):
    r"""
    Build reduced density matrix of nearest-neighbours
    
        i) C1--1 1(0)--T1--2(1) = C1--T1--1
           0          3(2)      0  2

        ii) C1--T1--1 1(0)--C2   = C1--T1-----C2
            0   2           |      0   2   3--T2
                      4(2)--T2                1 
                          3(1)
        
        Reshape auxiliary indices of T's and append a, a*, and last T
        
        iii) C2----------T2-----------------1
             |           |----\
             |           4     5
             |           4(1)  5(1)                  C--T-------0
             T1--2 2(2)--a[6(0)]------------8(4)   = T--A[4,5]==2,3
             | \-3 3(2)--|-----a*[9(0)]-----11(4)    C--T-------1
             |           7(3)  10(2)
             |           7(2)  10(3)
             C1-0 0(1)---T4-----------------12(0)
             
        iv) C--T-------0   0(1)--T-------C
            T--A[4,5]==2,3 2,3===A[6,7]--T = rho_4,6;5,7
            C--T-------1   1(0)--T-------C


        Vertical: {11,22,,33,44}  {A2,A4}
        Horizontal: {44,11,22,33} {A1,A3}
    """
    rho11=einsum(Cs[0],(0,1),Ts[0],(1,2,3),(0,2,3))
    rho22=einsum(Cs[1],(0,1),Ts[1],(1,2,3),(0,2,3))
    rho_12=einsum(rho11,(0,1,2),rho22,(1,3,4),(0,3,2,4)) #_12 denote the index of the corner tensor in the rho

    rho33=einsum(Cs[2],(0,1),Ts[2],(1,2,3),(0,2,3))
    rho44=einsum(Cs[3],(0,1),Ts[3],(1,2,3),(0,2,3))
    rho_34=einsum(rho33,(0,1,2),rho44,(1,3,4),(0,3,2,4))

    rho_12=rho_12.reshape([Cs[0].shape[0],]*2+[As[0].shape[1],]*4)
    # a {ruld} A2 ,A1
    a = As[1]
    rho_12=einsum(rho_12,(0,1,2,3,4,5),a,(6,4,2,7,8),a.conj(),(9,5,3,10,11),Ts[3].reshape([Cs[0].shape[0],]*2+[a.shape[1],]*2),(12,0,7,10),(12,1,8,11,6,9))
    # a {ldru} A4, A3
    a = As[3]
    rho_34=rho_34.reshape([Cs[0].shape[0],]*2+[a.shape[1],]*4)
    rho_34=einsum(rho_34,(0,1,2,3,4,5),a,(6,4,2,7,8),a.conj(),(9,5,3,10,11),Ts[1].reshape([Cs[0].shape[0],]*2+[a.shape[1],]*2),(12,0,7,10),(12,1,8,11,6,9))


    rho=einsum(rho_12,(0,1,2,3,4,5),rho_34,(1,0,2,3,6,7),(4,6,5,7))
    
    # symmetrize and normalize
    rho= rho.reshape([a.shape[0]**2,]*2)
    rho= rho+rho.transpose(1,0) #braket symmetry
    rho= (rho/rho.trace()).reshape([a.shape[0]]*4)
    
    return rho

def chunked_einsum_pair(equation, A, B, chunk_size=4, prefer_first=True):
    """
    Memory-friendly pairwise einsum.

    Parameters
    ----------
    equation : str
        Einsum equation of the form 'SUBSA,SUBSB->OUTSUBS'.
        Example: 'abcd,eafg->efgbcd'
    A, B : torch.Tensor
        Input tensors.
    chunk_size : int
        How many slices of the chosen contracted index to multiply at once.
        Tune this based on available memory.
    prefer_first : bool
        We try to chunk along a contracted index that lives in the first tensor.
        If not possible, we swap (B,A) internally.

    Returns
    -------
    torch.Tensor
        The full contraction result, identical to torch.einsum(equation, A, B),
        but computed in chunks to reduce peak memory.
    """

    # Parse equation
    lhs, out_subs = equation.split("->")
    subsA, subsB = lhs.split(",")

    # Decide which side we'll chunk
    #
    # We want an index char that:
    #  - appears in BOTH inputs,
    #  - does NOT appear in the output (so it's actually summed over),
    #  - ideally comes from the preferred tensor.
    #
    def find_contracted_idx(sa, sb, so):
        for ch in sa:
            if ch in sb and ch not in so:
                return ch
        return None

    contract_char_Afirst = find_contracted_idx(subsA, subsB, out_subs)
    contract_char_Bfirst = find_contracted_idx(subsB, subsA, out_subs)

    # We'll possibly swap A<->B (and their subscripts) if it's "easier"
    swapped = False
    if prefer_first and contract_char_Afirst is not None:
        contract_char = contract_char_Afirst
    elif (not prefer_first) and contract_char_Bfirst is not None:
        # prefer second
        contract_char = contract_char_Bfirst
        # swap tensors and labels so chunked tensor is again 'A'
        A, B = B, A
        subsA, subsB = subsB, subsA
        swapped = True
    elif contract_char_Afirst is not None:
        contract_char = contract_char_Afirst
    elif contract_char_Bfirst is not None:
        contract_char = contract_char_Bfirst
        A, B = B, A
        subsA, subsB = subsB, subsA
        swapped = True
    else:
        # Fallback: no contracted index? (then there's no big sum;
        # just do normal einsum in one go)
        return torch.einsum(equation, A, B)

    # Locate which axis in each tensor is that contracted index
    dimA = subsA.index(contract_char)
    dimB = subsB.index(contract_char)

    # Sanity: those dimensions must match
    full_size = A.shape[dimA]
    assert full_size == B.shape[dimB], \
        f"Mismatch along contracted dim '{contract_char}'"

    # We'll accumulate partial results
    result = None

    # We'll build the effective einsum equation *after* any swap.
    effective_equation = f"{subsA},{subsB}->{out_subs}"

    # Chunk loop
    for start in range(0, full_size, chunk_size):
        end = min(start + chunk_size, full_size)

        Aslice = A.narrow(dimA, start, end - start)
        Bslice = B.narrow(dimB, start, end - start)

        part = torch.einsum(effective_equation, Aslice, Bslice)
        if result is None:
            result = part
        else:
            result = result + part

    return result

def rho_2x2_h1_chunk_old(A,Cs,Ts,chunk_size=8):
    '''build density matrix of next nearest-neighbours'''



    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts
    a = A #uldr

    CT1 = enlarged_C_QR(C1,T1)
    C_n14 = einsum(CT1,(0,3,4,2),T4,(14,0,5,15),(14,5,15,3,4,2))
    C_n14 = einsum(C_n14,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    C_n14 = einsum(C_n14,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))
    #rho_C = enlarged_C_full_QR(a,CT,T)

    a = A.permute(0, 2,3,4,1)  # rotate A to ldru
    C_n4 = enlarged_C_dl(a, C4, T4,T3)

    C_n14 = einsum(C_n4,(13,14,15,0,1,2), C_n14,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5))


    a = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    CT2 = enlarged_C_QR(C2,T2)
    C_n21 = einsum(CT2,(0,3,4,2),T1,(14,0,5,15),(14,5,15,3,4,2))
    C_n21 = einsum(C_n21,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    C_n21 = einsum(C_n21,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))

    a = A.permute(0, 3, 4, 1, 2)  # rotate A to drul
    C_n3 = enlarged_C_dl(a, C3, T3,T2)

    C_n23 = einsum(C_n21,(13,11,12,14,15,0,1,2), C_n3,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))

    #rho = einsum(C_n14,(13,14,15,11,12,3,4,5),C_n23,(3,4,5,21,22,13,14,15),(11,21,12,22))
    rho = chunked_einsum_pair(
        'ABCGHIJK,IJKLMABC->GLHM',
        C_n14, C_n23,
        chunk_size=chunk_size
    )

    #rho_C = einsum('abbdefgh -> adefgh',C_n)
    #rho = einsum(rho_C,(13,14,15,0,1,2),C_n,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5)) 
    #rho = einsum(rho,(13,14,15,11,12,3,4,5),rho,(3,4,5,21,22,13,14,15),(11,21,12,22))

    # symmetrize and normalize
    rho= rho.reshape([a.shape[0]**2,]*2)
    rho= rho+rho.transpose(1,0)
    rho= (rho/rho.trace()).reshape([a.shape[0]]*4)

    return rho

def rho_2x2_h1_chunk(A,Cs,Ts,chunk_size=1):
    '''build density matrix of next nearest-neighbours'''



    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts
    a = A #uldr

    CT1 = enlarged_C_QR(C1,T1)
    #C_n14 = einsum(CT1,(0,3,4,2),T4,(14,0,5,15),(14,5,15,3,4,2))


    aldru = A.permute(0, 2,3,4,1)  # rotate A to ldru
    C_n4 = enlarged_C_dl(aldru, C4, T4,T3)

    aruld = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    CT2 = enlarged_C_QR(C2,T2)
    #C_n21 = einsum(CT2,(0,3,4,2),T1,(14,0,5,15),(14,5,15,3,4,2))


    adrul = A.permute(0, 3, 4, 1, 2)  # rotate A to drul
    C_n3 = enlarged_C_dl(adrul, C3, T3,T2)

    dimC_n14 = -1
    dimC_n21 = 0

    full_size = CT1.shape[dimC_n14]
    result = None
    for start in range(0, full_size, chunk_size):
        end = min(start + chunk_size, full_size)

        CT1_chunk = CT1.narrow(dimC_n14, start, end - start)

        C_n14_chunk = einsum(CT1_chunk,(0,3,4,2),T4,(14,0,5,15),(14,5,15,3,4,2))
        C_n14_chunk = einsum(C_n14_chunk,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
        C_n14_chunk = einsum(C_n14_chunk,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))

        C_n14_chunk = einsum(C_n4,(13,14,15,0,1,2), C_n14_chunk,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5))


        T1_chunk = T1.narrow(dimC_n21, start, end - start)
        C_n21_chunk = einsum(CT2,(0,3,4,2),T1_chunk,(14,0,5,15),(14,5,15,3,4,2))
        C_n21_chunk = einsum(C_n21_chunk,(14,5,15,3,4,2),aruld,(11,3,5,6,7),(14,15,11,6,7,4,2))
        C_n21_chunk = einsum(C_n21_chunk,(14,15,11,6,7,4,2),aruld.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))


        C_n23_chunk = einsum(C_n21_chunk,(13,11,12,14,15,0,1,2), C_n3,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))

        #print(f"shapes C_n14_chunk: {C_n14_chunk.shape}, C_n23_chunk: {C_n23_chunk.shape}")
        '''
        rho_chunk = chunked_einsum_pair(
        'ABCGHIJK,IJKLMABC->GLHM',
        C_n14_chunk, C_n23_chunk,
        chunk_size=chunk_size
        )
        '''
        rho_chunk = einsum(C_n14_chunk,(13,14,15,11,12,3,4,5),C_n23_chunk,(3,4,5,21,22,13,14,15),(11,21,12,22))

        if result is None:
            result = rho_chunk
        else:
            result += rho_chunk
    
    
    rho = result

    '''
    rho = chunked_einsum_pair(
        'ABCGHIJK,IJKLMABC->GLHM',
        C_n14, C_n23,
        chunk_size=chunk_size
    )
    '''
    #rho_C = einsum('abbdefgh -> adefgh',C_n)
    #rho = einsum(rho_C,(13,14,15,0,1,2),C_n,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5)) 
    #rho = einsum(rho,(13,14,15,11,12,3,4,5),rho,(3,4,5,21,22,13,14,15),(11,21,12,22))

    # symmetrize and normalize
    rho= rho.reshape([a.shape[0]**2,]*2)
    rho= rho+rho.transpose(1,0)
    rho= (rho/rho.trace()).reshape([a.shape[0]]*4)

    return rho

#T here using double leg tensor
def rho_2x2_h1(A,Cs,Ts):
    '''build density matrix of next nearest-neighbours'''



    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts
    a = A #uldr

    CT1 = enlarged_C_QR(C1,T1)
    C_n14 = einsum(CT1,(0,3,4,2),T4,(14,0,5,15),(14,5,15,3,4,2))
    C_n14 = einsum(C_n14,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    C_n14 = einsum(C_n14,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))
    #rho_C = enlarged_C_full_QR(a,CT,T)

    a = A.permute(0, 2,3,4,1)  # rotate A to ldru
    C_n4 = enlarged_C_dl(a, C4, T4,T3)

    C_n14 = einsum(C_n4,(13,14,15,0,1,2), C_n14,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5))


    a = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    CT2 = enlarged_C_QR(C2,T2)
    C_n21 = einsum(CT2,(0,3,4,2),T1,(14,0,5,15),(14,5,15,3,4,2))
    C_n21 = einsum(C_n21,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    C_n21 = einsum(C_n21,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))

    a = A.permute(0, 3, 4, 1, 2)  # rotate A to drul
    C_n3 = enlarged_C_dl(a, C3, T3,T2)

    C_n23 = einsum(C_n21,(13,11,12,14,15,0,1,2), C_n3,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))

    rho = einsum(C_n14,(13,14,15,11,12,3,4,5),C_n23,(3,4,5,21,22,13,14,15),(11,21,12,22))

    #rho_C = einsum('abbdefgh -> adefgh',C_n)
    #rho = einsum(rho_C,(13,14,15,0,1,2),C_n,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5)) 
    #rho = einsum(rho,(13,14,15,11,12,3,4,5),rho,(3,4,5,21,22,13,14,15),(11,21,12,22))

    # symmetrize and normalize
    rho= rho.reshape([a.shape[0]**2,]*2)
    rho= rho+rho.transpose(1,0)
    rho= (rho/rho.trace()).reshape([a.shape[0]]*4)

    return rho

def rho_2x2_diag_chunk_old(A,Cs,Ts,chunk_size=2):
    '''build density matrix of next nearest-neighbours'''
    '''connecting diagonal corners from bottom left to top right'''



    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts
    a = A #uldr

    C_n1 = enlarged_C_dl(a, C1, T1,T4)

    #CT1 = enlarged_C_QR(C1,T1)
    #C_n14 = einsum(CT1,(0,3,4,2),T4,(14,0,5,15),(14,5,15,3,4,2))
    #C_n14 = einsum(C_n14,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    #C_n14 = einsum(C_n14,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))
    #rho_C = enlarged_C_full_QR(a,CT,T)

    a = A.permute(0, 2,3,4,1)  # rotate A to ldru
    CT4 = enlarged_C_QR(C4,T4)
    C_n43 = einsum(CT4,(0,3,4,2),T3,(14,0,5,15),(14,5,15,3,4,2))
    C_n43 = einsum(C_n43,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    C_n43 = einsum(C_n43,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))

    #C_n4 = enlarged_C_dl(a, C4, T4,T3)
    #C_n14 = einsum(C_n4,(13,14,15,0,1,2), C_n14,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5))

    #C_n41 = einsum(C_n43,(13,11,12,14,15,0,1,2), C_n1,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))
    C_n43 = einsum(C_n43,(13,11,12,14,15,0,1,2), C_n1,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))




    a = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    CT2 = enlarged_C_QR(C2,T2)
    C_n21 = einsum(CT2,(0,3,4,2),T1,(14,0,5,15),(14,5,15,3,4,2))
    C_n21 = einsum(C_n21,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    C_n21 = einsum(C_n21,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))

    a = A.permute(0, 3, 4, 1, 2)  # rotate A to drul
    C_n3 = enlarged_C_dl(a, C3, T3,T2)

    #C_n23 = einsum(C_n21,(13,11,12,14,15,0,1,2), C_n3,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))
    C_n21 = einsum(C_n21,(13,11,12,14,15,0,1,2), C_n3,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))

    #rho = einsum(C_n41,(13,14,15,11,12,3,4,5),C_n23,(3,4,5,21,22,13,14,15),(11,21,12,22))
    rho = chunked_einsum_pair(
        'ABCGHIJK,IJKLMABC->GLHM',
        C_n43, C_n21,
        chunk_size=chunk_size
    )

    #rho_C = einsum('abbdefgh -> adefgh',C_n)
    #rho = einsum(rho_C,(13,14,15,0,1,2),C_n,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5)) 
    #rho = einsum(rho,(13,14,15,11,12,3,4,5),rho,(3,4,5,21,22,13,14,15),(11,21,12,22))

    # symmetrize and normalize
    rho= rho.reshape([a.shape[0]**2,]*2)
    rho= rho+rho.transpose(1,0)
    rho= (rho/rho.trace()).reshape([a.shape[0]]*4)

    return rho


# Einsum equation for C_n with a.conj(): (14,15,11,6,7,4,2),(12,4,15,10,13)->(14,11,12,6,10,2,7,13)
# Letters: abcdefg,hfbij->achdigej; block_dim 'a' in output and only in first tensor
def _contract_Cn_aconj(C_n, a_conj, use_omeinsum=False, omeinsum_batch_size=4):
    if use_omeinsum and OMEINSUM_AVAILABLE and C_n.is_cuda:
        fn = OMEinsum("abcdefg,hfbij->achdigej", block_dim="a", batch_size=omeinsum_batch_size, use_checkpoint=False, log_path=False)
        return fn(C_n, a_conj)
    return chunked_einsum_pair("abcdefg,hfbij->achdigej", C_n, a_conj, chunk_size=omeinsum_batch_size)


# Helpers for rho_2x2_diag_omeinsum: all use OMEinsum (require CUDA + omeinsum installed)
def _omeinsum_Cn_a(C_n, a, batch_size=4):
    """(14,5,15,3,4,2),(11,3,5,6,7)->(14,15,11,6,7,4,2); eq: abcdef,gdbjk->acgjkef, block_dim a."""
    fn = OMEinsum("abcdef,gdbjk->acgjkef", block_dim="a", batch_size=batch_size, use_checkpoint=False, log_path=False)
    return fn(C_n, a)


def _omeinsum_Cn_aconj(C_n, a_conj, batch_size=4):
    """(14,15,11,6,7,4,2),(12,4,15,10,13)->(14,11,12,6,10,2,7,13); eq: abcdefg,hfbij->achdigej, block_dim a."""
    fn = OMEinsum("abcdefg,hfbij->achdigej", block_dim="a", batch_size=batch_size, use_checkpoint=False, log_path=False)
    return fn(C_n, a_conj)


def _omeinsum_Cn21_Cn3(C_n21_chunk, C_n3, batch_size=4):
    """(13,11,12,14,15,0,1,2),(0,1,2,3,4,5)->(13,14,15,11,12,3,4,5); eq: ABCDEFGH,FGHIJK->ADEBCIJK, block_dim A."""
    fn = OMEinsum("ABCDEFGH,FGHIJK->ADEBCIJK", block_dim="A", batch_size=batch_size, use_checkpoint=False, log_path=False)
    return fn(C_n21_chunk, C_n3)


def _omeinsum_Cn43_Cn1chunk(C_n43, C_n1_chunk, batch_size=4):
    """(13,11,12,14,15,0,1,2),(0,1,2,3,4,5)->(13,14,15,11,12,3,4,5); same eq as above, block_dim A."""
    fn = OMEinsum("ABCDEFGH,FGHIJK->ADEBCIJK", block_dim="A", batch_size=batch_size, use_checkpoint=False, log_path=False)
    return fn(C_n43, C_n1_chunk)


def _omeinsum_rho_chunk(C_n41_chunk, C_n23_chunk, batch_size=4):
    """Contract C_n41 with C_n23 after reordering C_n23 to (3,4,5,21,22,13,14,15)."""
    C_n23_chunk = C_n23_chunk.permute(5, 6, 7, 3, 4, 0, 1, 2)
    fn = OMEinsum("ABCDEFGH,FGHIJABC->DIEJ", block_dim="D", batch_size=batch_size, use_checkpoint=False, log_path=False)
    return fn(C_n41_chunk, C_n23_chunk)


def _omeinsum_rho2x2_diag_v2_left(CT4, T3, a_ldru, C_n1_chunk, batch_size=4):
    """Fused left branch for rho_2x2_diag_chunk_v2."""
    fn = OMEinsum(
        "abcd,eafg,hbfij,kcglm,djmnop->eilhknop",
        block_dim="e",
        batch_size=batch_size,
        use_checkpoint=False,
        log_path=False,
    )
    return fn(CT4, T3, a_ldru, a_ldru.conj(), C_n1_chunk)


def _omeinsum_rho2x2_diag_v2_right(CT2, T1_chunk, a_ruld, C_n3, batch_size=4):
    """Fused right branch for rho_2x2_diag_chunk_v2."""
    fn = OMEinsum(
        "abcd,eafg,hbfij,kcglm,djmnop->eilhknop",
        block_dim="n",
        batch_size=batch_size,
        use_checkpoint=False,
        log_path=False,
    )
    return fn(CT2, T1_chunk, a_ruld, a_ruld.conj(), C_n3)


#T here using double leg tensor
def rho_2x2_diag_chunk(A,Cs,Ts,chunk_size=4, use_omeinsum=False, omeinsum_batch_size=4):
    '''build density matrix of next nearest-neighbours'''
    '''connecting diagonal corners from bottom left to top right'''



    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts
    a = A #uldr

    C_n1 = enlarged_C_dl(a, C1, T1,T4)

    #CT1 = enlarged_C_QR(C1,T1)
    #C_n14 = einsum(CT1,(0,3,4,2),T4,(14,0,5,15),(14,5,15,3,4,2))
    #C_n14 = einsum(C_n14,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    #C_n14 = einsum(C_n14,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))
    #rho_C = enlarged_C_full_QR(a,CT,T)

    a = A.permute(0, 2,3,4,1)  # rotate A to ldru
    CT4 = enlarged_C_QR(C4,T4)
    C_n43 = einsum(CT4,(0,3,4,2),T3,(14,0,5,15),(14,5,15,3,4,2))
    C_n43 = einsum(C_n43,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    C_n43 = _contract_Cn_aconj(C_n43, a.conj(), use_omeinsum=use_omeinsum, omeinsum_batch_size=omeinsum_batch_size)

    #C_n4 = enlarged_C_dl(a, C4, T4,T3)
    #C_n14 = einsum(C_n4,(13,14,15,0,1,2), C_n14,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5))

    #a = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    CT2 = enlarged_C_QR(C2,T2)
    C_n21 = einsum(CT2,(0,3,4,2),T1,(14,0,5,15),(14,5,15,3,4,2))
    #C_n21 = einsum(C_n21,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))


    a = A.permute(0, 3, 4, 1, 2)  # rotate A to drul
    C_n3 = enlarged_C_dl(a, C3, T3,T2)


    #C_n41 = einsum(C_n43,(13,11,12,14,15,0,1,2), C_n1,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))

    dimC_n41 = -3
    dimC_n21 = 0

    full_size = C_n21.shape[dimC_n21] 

    result = None
    a = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld

    for start in range(0, full_size, chunk_size):
        end = min(start + chunk_size, full_size)

        C_n21_chunk = C_n21.narrow(dimC_n21, start, end - start)
        
        
        C_n21_chunk = einsum(C_n21_chunk,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
        C_n21_chunk = _contract_Cn_aconj(C_n21_chunk, a.conj(), use_omeinsum=use_omeinsum, omeinsum_batch_size=omeinsum_batch_size)

        C_n23_chunk = einsum(C_n21_chunk,(13,11,12,14,15,0,1,2), C_n3,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))

        C_n1_chunk = C_n1.narrow(dimC_n41, start, end - start)

        C_n41_chunk = einsum(C_n43,(13,11,12,14,15,0,1,2), C_n1_chunk,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))
        '''
        rho_chunk = chunked_einsum_pair(
            'ABCGHIJK,IJKLMABC->GLHM',
            C_n41_chunk, C_n23_chunk,
            chunk_size=chunk_size
        )
        '''
        #print(f"shapes C_n41_chunk: {C_n41_chunk.shape}, C_n23_chunk: {C_n23_chunk.shape}")
        rho_chunk = einsum(C_n41_chunk,(13,14,15,11,12,3,4,5),C_n23_chunk,(3,4,5,21,22,13,14,15),(11,21,12,22))

        if result is None:
            result = rho_chunk
        else:
            result += rho_chunk
    
    
    
    rho = result
            

    #C_n21 = einsum(C_n21,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))

    #C_n23 = einsum(C_n21,(13,11,12,14,15,0,1,2), C_n3,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))

    #rho = einsum(C_n41,(13,14,15,11,12,3,4,5),C_n23,(3,4,5,21,22,13,14,15),(11,21,12,22))
    #rho = chunked_einsum_pair(
    #    'ABCGHIJK,IJKLMABC->GLHM',
    #    C_n41, C_n23,
    #    chunk_size=chunk_size
    #)

    #rho_C = einsum('abbdefgh -> adefgh',C_n)
    #rho = einsum(rho_C,(13,14,15,0,1,2),C_n,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5)) 
    #rho = einsum(rho,(13,14,15,11,12,3,4,5),rho,(3,4,5,21,22,13,14,15),(11,21,12,22))

    # symmetrize and normalize
    rho= rho.reshape([a.shape[0]**2,]*2)
    rho= rho+rho.transpose(1,0)
    rho= (rho/rho.trace()).reshape([a.shape[0]]*4)

    return rho


def rho_2x2_diag_omeinsum(A, Cs, Ts, chunk_size=4, batch_size=4):
    """Build the diagonal 2x2 reduced density matrix using OMEinsum for the heavy contractions."""
    if not OMEINSUM_AVAILABLE:
        raise RuntimeError("rho_2x2_diag_omeinsum requires omeinsum")
    if not A.is_cuda:
        raise RuntimeError("rho_2x2_diag_omeinsum requires CUDA tensors")

    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts

    C_n1 = enlarged_C_dl(A, C1, T1, T4)

    a_ldru = A.permute(0, 2, 3, 4, 1)
    CT4 = enlarged_C_QR(C4, T4)

    CT2 = enlarged_C_QR(C2, T2)

    a_drul = A.permute(0, 3, 4, 1, 2)
    C_n3 = enlarged_C_dl(a_drul, C3, T3, T2)

    result = None
    a_ruld = A.permute(0, 4, 1, 2, 3)
    shared_dim = 0
    full_size = T1.shape[shared_dim]

    for start in range(0, full_size, chunk_size):
        end = min(start + chunk_size, full_size)

        T3_chunk = T3.narrow(shared_dim, start, end - start)
        C_n43_chunk = einsum(CT4, (0, 3, 4, 2), T3_chunk, (14, 0, 5, 15), (14, 5, 15, 3, 4, 2))
        C_n43_chunk = _omeinsum_Cn_a(C_n43_chunk, a_ldru, batch_size=batch_size)
        C_n43_chunk = _omeinsum_Cn_aconj(C_n43_chunk, a_ldru.conj(), batch_size=batch_size)
        C_n41_chunk = _omeinsum_Cn43_Cn1chunk(C_n43_chunk, C_n1, batch_size=batch_size)

        T1_chunk = T1.narrow(shared_dim, start, end - start)
        C_n21_chunk = einsum(CT2, (0, 3, 4, 2), T1_chunk, (14, 0, 5, 15), (14, 5, 15, 3, 4, 2))
        C_n21_chunk = _omeinsum_Cn_a(C_n21_chunk, a_ruld, batch_size=batch_size)
        C_n21_chunk = _omeinsum_Cn_aconj(C_n21_chunk, a_ruld.conj(), batch_size=batch_size)
        C_n23_chunk = _omeinsum_Cn21_Cn3(C_n21_chunk, C_n3, batch_size=batch_size)

        rho_chunk = _omeinsum_rho_chunk(C_n41_chunk, C_n23_chunk, batch_size=batch_size)
        result = rho_chunk if result is None else result + rho_chunk

    rho = result.reshape([a_ruld.shape[0] ** 2] * 2)
    rho = rho + rho.transpose(1, 0)
    rho = (rho / rho.trace()).reshape([a_ruld.shape[0]] * 4)

    return rho


def rho_2x2_diag_chunk_v2_omeinsum(A, Cs, Ts, chunk_size=4, batch_size=4):
    """OMEinsum version of rho_2x2_diag_chunk_v2."""
    if not OMEINSUM_AVAILABLE:
        raise RuntimeError("rho_2x2_diag_chunk_v2_omeinsum requires omeinsum")
    if not A.is_cuda:
        raise RuntimeError("rho_2x2_diag_chunk_v2_omeinsum requires CUDA tensors")

    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts

    a_uldr = A
    a_ldru = A.permute(0, 2, 3, 4, 1)
    a_ruld = A.permute(0, 4, 1, 2, 3)
    a_drul = A.permute(0, 3, 4, 1, 2)

    C_n1 = enlarged_C_dl(a_uldr, C1, T1, T4)
    C_n3 = enlarged_C_dl(a_drul, C3, T3, T2)
    CT4 = enlarged_C_QR(C4, T4)
    CT2 = enlarged_C_QR(C2, T2)

    chunk_dim_left = 3
    chunk_dim_right = 0
    full_size = T1.shape[chunk_dim_right]
    if C_n1.shape[chunk_dim_left] != full_size:
        raise ValueError(
            f"Incompatible chunk dimensions in rho_2x2_diag_chunk_v2_omeinsum: "
            f"T1 dim {full_size} != C_n1 dim {C_n1.shape[chunk_dim_left]}"
        )

    result = None

    for start in range(0, full_size, chunk_size):
        end = min(start + chunk_size, full_size)
        width = end - start

        C_n1_chunk = C_n1.narrow(chunk_dim_left, start, width)
        C_n41_chunk = _omeinsum_rho2x2_diag_v2_left(
            CT4,
            T3,
            a_ldru,
            C_n1_chunk,
            batch_size=batch_size,
        )

        T1_chunk = T1.narrow(chunk_dim_right, start, width)
        C_n23_chunk = _omeinsum_rho2x2_diag_v2_right(
            CT2,
            T1_chunk,
            a_ruld,
            C_n3,
            batch_size=batch_size,
        )

        #rho_chunk = _omeinsum_rho_chunk(C_n41_chunk, C_n23_chunk, batch_size=batch_size)
        rho_chunk = chunked_einsum_pair(
            'ABCGHIJK,IJKLMABC->GLHM',
            C_n41_chunk, C_n23_chunk,
            chunk_size=chunk_size
        )
        result = rho_chunk if result is None else result + rho_chunk

    rho = result.reshape([a_ruld.shape[0] ** 2] * 2)
    rho = rho + rho.transpose(1, 0)
    rho = (rho / rho.trace()).reshape([a_ruld.shape[0]] * 4)

    return rho


def rho_2x2_diag_chunk_v2(A, Cs, Ts, chunk_size=4, use_omeinsum=False, omeinsum_batch_size=4):
    """Chunked diagonal 2x2 reduced density matrix with lower peak memory than rho_2x2_diag_chunk.

    Compared to rho_2x2_diag_chunk, this version fuses the left and right branch builds so the
    explicit C_n43_pre and C_n21_chunk intermediates are never materialized as standalone tensors.
    """
    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts

    a_uldr = A
    a_ldru = A.permute(0, 2, 3, 4, 1)
    a_ruld = A.permute(0, 4, 1, 2, 3)
    a_drul = A.permute(0, 3, 4, 1, 2)

    C_n1 = enlarged_C_dl(a_uldr, C1, T1, T4)
    C_n3 = enlarged_C_dl(a_drul, C3, T3, T2)
    CT4 = enlarged_C_QR(C4, T4)
    CT2 = enlarged_C_QR(C2, T2)

    # Match the same summed final rho leg as rho_2x2_diag_chunk:
    # - slice C_n1 on its actual "2" axis (index 3), which becomes rho label 3
    # - slice T1 / C_n21_pre on its actual "14" axis (index 0), which also becomes rho label 3
    chunk_dim_left = 3
    chunk_dim_right = 0
    full_size = T1.shape[chunk_dim_right]
    if C_n1.shape[chunk_dim_left] != full_size:
        raise ValueError(
            f"Incompatible chunk dimensions in rho_2x2_diag_chunk_v2: "
            f"T1 dim {full_size} != C_n1 dim {C_n1.shape[chunk_dim_left]}"
        )

    result = None

    for start in range(0, full_size, chunk_size):
        end = min(start + chunk_size, full_size)
        width = end - start

        C_n1_chunk = C_n1.narrow(chunk_dim_left, start, width)
        C_n41_chunk = einsum(
            "abcd,eafg,hbfij,kcglm,djmnop->eilhknop",
            CT4,
            T3,
            a_ldru,
            a_ldru.conj(),
            C_n1_chunk,
        )

        T1_chunk = T1.narrow(chunk_dim_right, start, width)
        C_n23_chunk = einsum(
            "abcd,eafg,hbfij,kcglm,djmnop->eilhknop",
            CT2,
            T1_chunk,
            a_ruld,
            a_ruld.conj(),
            C_n3,
        )

        rho_chunk = einsum(
            C_n41_chunk,
            (13, 14, 15, 11, 12, 3, 4, 5),
            C_n23_chunk,
            (3, 4, 5, 21, 22, 13, 14, 15),
            (11, 21, 12, 22),
        )
        result = rho_chunk if result is None else result + rho_chunk

    rho = result.reshape([a_ruld.shape[0] ** 2] * 2)
    rho = rho + rho.transpose(1, 0)
    rho = (rho / rho.trace()).reshape([a_ruld.shape[0]] * 4)

    return rho


#T here using double leg tensor
def rho_2x2_diag(A,Cs,Ts):
    '''build density matrix of next nearest-neighbours'''
    '''connecting diagonal corners from bottom left to top right'''



    C1, C2, C3, C4 = Cs
    T1, T2, T3, T4 = Ts
    a = A #uldr

    C_n1 = enlarged_C_dl(a, C1, T1,T4)

    #CT1 = enlarged_C_QR(C1,T1)
    #C_n14 = einsum(CT1,(0,3,4,2),T4,(14,0,5,15),(14,5,15,3,4,2))
    #C_n14 = einsum(C_n14,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    #C_n14 = einsum(C_n14,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))
    #rho_C = enlarged_C_full_QR(a,CT,T)

    a = A.permute(0, 2,3,4,1)  # rotate A to ldru
    CT4 = enlarged_C_QR(C4,T4)
    C_n43 = einsum(CT4,(0,3,4,2),T3,(14,0,5,15),(14,5,15,3,4,2))
    C_n43 = einsum(C_n43,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    C_n43 = einsum(C_n43,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))

    #C_n4 = enlarged_C_dl(a, C4, T4,T3)
    #C_n14 = einsum(C_n4,(13,14,15,0,1,2), C_n14,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5))

    C_n41 = einsum(C_n43,(13,11,12,14,15,0,1,2), C_n1,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))




    a = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    CT2 = enlarged_C_QR(C2,T2)
    C_n21 = einsum(CT2,(0,3,4,2),T1,(14,0,5,15),(14,5,15,3,4,2))
    C_n21 = einsum(C_n21,(14,5,15,3,4,2),a,(11,3,5,6,7),(14,15,11,6,7,4,2))
    C_n21 = einsum(C_n21,(14,15,11,6,7,4,2),a.conj(),(12,4,15,10,13),(14,11,12,6,10,2,7,13))

    a = A.permute(0, 3, 4, 1, 2)  # rotate A to drul
    C_n3 = enlarged_C_dl(a, C3, T3,T2)

    C_n23 = einsum(C_n21,(13,11,12,14,15,0,1,2), C_n3,(0,1,2,3,4,5),(13,14,15,11,12,3,4,5))

    rho = einsum(C_n41,(13,14,15,11,12,3,4,5),C_n23,(3,4,5,21,22,13,14,15),(11,21,12,22))

    #rho_C = einsum('abbdefgh -> adefgh',C_n)
    #rho = einsum(rho_C,(13,14,15,0,1,2),C_n,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5)) 
    #rho = einsum(rho,(13,14,15,11,12,3,4,5),rho,(3,4,5,21,22,13,14,15),(11,21,12,22))

    # symmetrize and normalize
    rho= rho.reshape([a.shape[0]**2,]*2)
    rho= rho+rho.transpose(1,0)
    rho= (rho/rho.trace()).reshape([a.shape[0]]*4)

    return rho



def Svec():
    return 0.5*torch.asarray([[[1,0],[0,-1]], [[0,1],[1,0]], [[0,-1j],[1j,0]]],dtype=torch.complex128, device=device)

def SS():
    return einsum('xij,xkl->ikjl',Svec(),Svec()).real

def rot_op():
    return (-1j*torch.asarray([[0,-1j],[1j,0]],dtype=torch.complex128, device=device)).real

S= Svec()
SS_op= SS()
u= rot_op()


def observables(As,Cs,Ts):
    r"""
    Given boundary tensors C,T and on-site tensor a, evaluate
    and return expectation values of NN spin exchange and components of spin vectors
    """
    #adapt the following line for double leg tensor
    #reshape T
    #Ts = Ts.reshape(Ts.shape[0],Ts.shape[1],Ts.shape[2],Ts.shape[3]*Ts.shape[4])
    start_obs = time.time()
    rho_v= rho_2x1_v(As,Cs,Ts)


    #reorder Cs,Ts
    reoder = [3, 0, 1, 2]
    Cs = Cs[reoder]
    Ts = Ts[reoder]
    #reorder As
    As = As[reoder]

    rho_h= rho_2x1s(As,Cs,Ts)
    e= (einsum('ijab,xb,axiy,yj',rho_v,u,SS_op,u) + einsum('ijab,xb,axiy,yj',rho_h,u,SS_op,u))/2 # + einsum('jiba,xb,axiy,yj',rho_v,u,SS_op,u) + einsum('jiba,xb,axiy,yj',rho_h,u,SS_op,u))/4
    m= einsum('ijaj,xai->x',rho_v,S.real)
    end_obs = time.time()
    vprint("Time taken for observables:", end_obs - start_obs)
    return e, m


def observables_unbatched(A,Cs,Ts):
    r"""
    Given boundary tensors C,T and on-site tensor a, evaluate
    and return expectation values of NN spin exchange and components of spin vectors
    """
    #adapt the following line for double leg tensor

    start_obs = time.time()
    rho_v= rho_2x1_v(A,Cs,Ts)
    rho_h= rho_1x2_h(A,Cs,Ts)

    
    e= (einsum('ijab,xb,axiy,yj',rho_v,u,SS_op,u) + einsum('ijab,xb,axiy,yj',rho_h,u,SS_op,u)+ einsum('jiba,xb,axiy,yj',rho_v,u,SS_op,u) + einsum('jiba,xb,axiy,yj',rho_h,u,SS_op,u))/4
    m= einsum('ijaj,xai->x',rho_v,S.real)
    end_obs = time.time()
    vprint("Time taken for observables:", end_obs - start_obs)
    return e, m

#defining chunked version of rho_2x2_diag for OOM problem


def slice_on_label(T, spec, label, start, length):
    """Slice tensor T along the axis whose einsum label == `label`."""
    ax = spec.index(label)             # where `label` sits in the spec
    return T.narrow(ax, start, length) # cheap view for a contiguous range


#defining chunked version of rho_2x2_diag for OOM problem
def chunked_einsum_rho_C(C_n, rho_C, chunk_axis, chunk_size):
    # C_n: [i0, i1, ..., chunk_dim, ..., in]
    # a_conj: similarly with matching chunked index
    chunks = None
    Cn_chunks = []
    for i in range(0, C_n.shape[chunk_axis], chunk_size):
        sl = slice(i, i + chunk_size)
        #Cn_chunk = torch.index_select(C_n, chunk_axis, torch.arange(i, min(i+chunk_size, C_n.shape[chunk_axis]), device=C_n.device))
        Cn_chunk = slice_on_label(C_n, (14,11,12,6,10,2,7,13), 2, i, chunk_size)
     
        rho_C_chunk = rho_C[sl,...]
        rho = einsum(rho_C,(13,14,15,0,1,2),Cn_chunk,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5))
        rho2 = einsum(rho_C_chunk,(13,14,15,0,1,2),C_n,(0,11,12,1,2,3,4,5),(13,14,15,11,12,3,4,5))
        rho = einsum(rho,(13,14,15,11,12,3,4,5),rho2,(3,4,5,21,22,13,14,15),(11,21,12,22))

        if chunks is None:
            chunks = rho
        else:
            chunks += rho

    return chunks # Adjust output dimension accordingly


def observables_2x2(A,Cs,Ts):
    r"""
    Given boundary tensors C,T and on-site tensor a, evaluate
    and return expectation values of NN spin exchange and components of spin vectors
    """
    start_obs = time.time()
    rho_h1= rho_2x2_h1(A,Cs,Ts)

    #reorder Cs,Ts to evaluate v1 (v4)
    reoder = [3, 0, 1, 2] 
    Csv1 = [Cs[i] for i in reoder]#[C4, C1, C2, C3]
    Tsv1 = [Ts[i] for i in reoder]#[T4, T1, T2, T3]
    Av1 = A.permute(0, 2, 3, 4, 1)  # rotate A to ldru
    rho_v1 = rho_2x2_h1(Av1,Csv1,Tsv1)

    #reorder Cs,Ts to evaluate h2 (h3)
    reoder = [2, 3, 0, 1]
    Csh2 = [Cs[i] for i in reoder] #[C3, C4, C1, C2]
    Tsh2 = [Ts[i] for i in reoder] #[T3, T4, T1, T2]
    Ah2 = A.permute(0, 3, 4, 1, 2)  # rotate A to drul
    rho_h2 = rho_2x2_h1(Ah2,Csh2,Tsh2)

    #reorder Cs,Ts to evaluate v2 (v2)
    reoder = [1, 2, 3, 0]
    Csv2 = [Cs[i] for i in reoder] #[C2, C3, C4, C1]
    Tsv2 = [Ts[i] for i in reoder] #[T2, T3, T4, T1]
    Av2 = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    rho_v2 = rho_2x2_h1(Av2,Csv2,Tsv2)
    
    
    #e= (einsum('ijab,xb,axiy,yj',rho_h1,u,SS_op,u) + einsum('ijab,xb,axiy,yj',rho_h2,u,SS_op,u)+ einsum('ijab,xa,xbyj,yi',rho_v1,u,SS_op,u) + einsum('ijab,xa,xbyj,yi',rho_v1,u,SS_op,u) )/4
    eh1 = einsum('ijab,xb,axiy,yj',rho_h1,u,SS_op,u)
    eh2 = einsum('ijab,xb,axiy,yj',rho_h2,u,SS_op,u)
    ev1 = einsum('ijab,xa,xbyj,yi',rho_v1,u,SS_op,u)
    ev2 = einsum('ijab,xa,xbyj,yi',rho_v2,u,SS_op,u)

    e= (eh1 + ev2 )/2
    #e += (eh2 + ev2 )/4

    vprint(f"eh1: {eh1*2}, eh2: {eh2*2}, ev1: {ev1*2}, ev2: {ev2*2}")

    m= einsum('ijaj,xai->x',rho_h1,S.real)
    end_obs = time.time()
    vprint("Time taken for observables:", end_obs - start_obs)
    return e, m

def paulis(dtype=torch.complex128, device=None):
    I  = torch.eye(2, dtype=dtype, device=device)
    SX = torch.tensor([[0, 1],[1, 0]], dtype=dtype, device=device)
    SY = torch.tensor([[0, -1j],[1j, 0]], dtype=dtype, device=device)
    SZ = torch.tensor([[1, 0],[0,-1]], dtype=dtype, device=device)
    SP = torch.tensor([[0, 1],[0, 0]], dtype=dtype, device=device)  # raising
    SM = torch.tensor([[0, 0],[1, 0]], dtype=dtype, device=device)  # lowering
    return I, SX, SY, SZ, SP, SM


def R_y(theta, dtype=torch.complex128, device=None):
    """Rotation exp(i * theta * SY / 2) in closed form (unitary 2x2)."""
    I, _, SY, *_ = paulis(dtype=dtype, device=device)
    c = torch.cos(torch.as_tensor(theta/2, dtype=I.real.dtype, device=device))
    s = torch.sin(torch.as_tensor(theta/2, dtype=I.real.dtype, device=device))
    return c * I + 1j * s * SY

def paulis(dtype=torch.complex128, device=None):
    I  = torch.eye(2, dtype=dtype, device=device)
    SX = torch.tensor([[0, 1],[1, 0]], dtype=dtype, device=device)
    SY = torch.tensor([[0, -1j],[1j, 0]], dtype=dtype, device=device)
    SZ = torch.tensor([[1, 0],[0,-1]], dtype=dtype, device=device)
    SP = torch.tensor([[0, 1],[0, 0]], dtype=dtype, device=device)  # raising
    SM = torch.tensor([[0, 0],[1, 0]], dtype=dtype, device=device)  # lowering
    return I, SX, SY, SZ, SP, SM

def kron4(A, B):
    """Return two-site operator as rank-4 tensor (s1,s2,s1',s2')."""
    K = torch.kron(A, B)               # 4x4
    return K.reshape(2, 2, 2, 2)

def heisenberg_bond(J, dtype=torch.complex128, device=None):
    """H = J * S1·S2 for spin-1/2 as a rank-4 tensor."""
    I, SX, SY, SZ, *_ = paulis(dtype=dtype, device=device)
    H = (kron4(SX, SX) + kron4(SY, SY) + kron4(SZ, SZ)) / 4.0
    return (J * H).to(dtype)

def R_y(theta, dtype=torch.complex128, device=None):
    """Rotation exp(i * theta * SY / 2) in closed form (unitary 2x2)."""
    I, _, SY, *_ = paulis(dtype=dtype, device=device)
    c = torch.cos(torch.as_tensor(theta/2, dtype=I.real.dtype, device=device))
    s = torch.sin(torch.as_tensor(theta/2, dtype=I.real.dtype, device=device))
    return c * I + 1j * s * SY

def rotate_site2(H, R):
    """
    Apply (I ⊗ R) H (I ⊗ R)† for a two-site rank-4 tensor H.
    H: (2,2,2,2), R: (2,2)
    """
    I = torch.eye(2, dtype=H.dtype, device=H.device)
    U = torch.kron(I, R)                       # 4x4
    Hm = H.reshape(4, 4)
    Hrot = U @ Hm @ U.conj().T
    return Hrot.reshape(2, 2, 2, 2)

def swap_sites(H):
    """Swap 1↔2 on bra/ket: (s1,s2,s1',s2') → (s2,s1,s2',s1')."""
    return H.permute(1, 0, 3, 2).contiguous()

def op_heistriang_unif( dtype=torch.complex128, device=None):
    """
    par[0] = J  (main AFM exchange)
    optional par[1] = Jp (scale for swapped-bond orientation)
    Returns:
      op_AB: (I ⊗ R_y(120°)) (J S1·S2) (I ⊗ R_y(120°))†
      op_BA: site-swapped partner (scaled by Jp if provided)
      R:     the 120° rotation used (2x2)
    """
    #J = float(par[0])
    J=1
    H = heisenberg_bond(J, dtype=dtype, device=device)

    theta = 2* torch.pi / 3.0   # 120 degrees
    R = R_y(theta, dtype=dtype, device=device)
    R_inv = R_y(-theta, dtype=dtype, device=device)

    op_AB = rotate_site2(H, R).real          # corresponds to fscon with rot, conj(rot)
    op_BA = swap_sites(op_AB)           # corresponds to permute([2 1 4 3])
    op_AC = rotate_site2(H,R_inv).real
    op_AC = swap_sites(op_AC)
    op_BC = rotate_site2(op_AC, R.real)  
    op_CB = swap_sites(op_BC)

    #print(op_AB.real, op_AB.imag)

    #if len(par) > 1:
    #    Jp = float(par[1])
    #    op_BA = Jp * op_BA

    return op_AB, op_BA, R,op_AC,op_BC,op_CB

def observables_tri_Heisenberg(A,Cs,Ts):
    r"""
    Given boundary tensors C,T and on-site tensor a, evaluate
    and return expectation values of NN spin exchange and components of spin vectors
    """
    start_obs = time.time()
    rho_h1= rho_2x2_h1(A,Cs,Ts)

    #reorder Cs,Ts to evaluate v1 (v4)
    reoder = [3, 0, 1, 2] 
    Csv1 = [Cs[i] for i in reoder]#[C4, C1, C2, C3]
    Tsv1 = [Ts[i] for i in reoder]#[T4, T1, T2, T3]
    Av1 = A.permute(0, 2, 3, 4, 1)  # rotate A to ldru
    rho_v1 = rho_2x2_h1(Av1,Csv1,Tsv1)

    #reorder Cs,Ts to evaluate h2 (h3)
    reoder = [2, 3, 0, 1]
    Csh2 = [Cs[i] for i in reoder] #[C3, C4, C1, C2]
    Tsh2 = [Ts[i] for i in reoder] #[T3, T4, T1, T2]
    Ah2 = A.permute(0, 3, 4, 1, 2)  # rotate A to drul
    rho_h2 = rho_2x2_h1(Ah2,Csh2,Tsh2)

    #reorder Cs,Ts to evaluate v2 (v2)
    reoder = [1, 2, 3, 0]
    Csv2 = [Cs[i] for i in reoder] #[C2, C3, C4, C1]
    Tsv2 = [Ts[i] for i in reoder] #[T2, T3, T4, T1]
    Av2 = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    rho_v2 = rho_2x2_h1(Av2,Csv2,Tsv2)

    #evaluate diagonal bond
    rho_diag = rho_2x2_diag(A,Cs,Ts)

    #rotation matrix for 120 spiral order
    #rot=expm(i*2*pi/3*SIGMAY/2);
    theta = 2 * torch.pi / 3.0   # 120 degrees
    u = R_y(theta).real

  
    #eh1 = einsum('ijab,xj,axiy,yb',rho_h1,u,SS_op,u)
    #ev1 = einsum('ijab,xj,axiy,yb',rho_v1,u,SS_op,u)
    #ediag = einsum('ijab,xa,xbyj,yi',rho_diag,u,SS_op,u)

    op_AB, op_BA, R,op_AC,op_BC,op_CB = op_heistriang_unif(device= device)


    #eh1 = einsum('ijab, ijab',rho_h1,op_AB)
    #ev1 = einsum('ijab, ijab',rho_v1,op_BC)
    #ev1 = einsum('ijab, ijab',rho_v1,op_AB)
    eh2 = einsum('ijab, ijab',rho_h2,op_AB)
    #ev2 = einsum('ijab, ijab',rho_v2,op_AC)
    ev2 = einsum('ijab, ijab',rho_v2,op_AB)
    ediag = einsum('ijab,ijab',rho_diag,op_AB)
    #ediag2 = einsum('ijab,ijab',rho_diag,op_BA)


    #e= (eh1 + ev1 + ediag )/3
    #
    e = (eh2 + ev2 + ediag )/3
    #print(f"eh1: {eh1*3}, ev1:{ev1*3}, ediag: {ediag2*3}")
    vprint(f"eh2: {eh2*3}, ev2:{ev2*3}, ediag: {ediag*3}")
    vprint(f"Total energy per site: {e*3}")
    m = einsum('ijaj,xai->x',rho_h1,S.real)
    end_obs = time.time()
    vprint("Time taken for observables:", end_obs - start_obs)
    return e, m


def observablesJ1J2(A,Cs,Ts,J1,J2):
    r"""
    Given boundary tensors C,T and on-site tensor a, evaluate
    and return expectation values of NN spin exchange and components of spin vectors
    """

    if J2 != 0:
        rho= rho_2x2_diag(A,Cs,Ts)
        #diag term no rotation needed
        e_j2 = einsum('ijab,abij',rho,SS_op)*J2
    else:
        e_j2 = 0


    #T = T.reshape(T.shape[0],T.shape[1],T.shape[2]*T.shape[3])


    #rho= rho_2x1(a,C,T)
    rho_h1= rho_2x2_h1(A,Cs,Ts)

     #reorder Cs,Ts to evaluate v2 (v2)
    reoder = [1, 2, 3, 0]
    Csv2 = [Cs[i] for i in reoder] #[C2, C3, C4, C1]
    Tsv2 = [Ts[i] for i in reoder] #[T2, T3, T4, T1]
    Av2 = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    rho_v2 = rho_2x2_h1(Av2,Csv2,Tsv2)

    e_j1_h1= einsum('ijab,xb,axiy,yj',rho_h1,u,SS_op,u) * J1
    e_j1_v2= einsum('ijab,xa,xbyj,yi',rho_v2,u,SS_op,u) * J1

    e_j1 = (e_j1_h1 + e_j1_v2)/2

    m= einsum('ijaj,xai->x',rho,S.real)
    e = e_j1 + e_j2

    vprint(f"J1 term: {e_j1*2}, J2 term: {e_j2*2}")

    return e, m

def observables_tri_Heisenberg_chunk(A, Cs, Ts, use_omeinsum=False, use_rho_omeinsum=False, omeinsum_batch_size=4):
    r"""
    Given boundary tensors C,T and on-site tensor a, evaluate
    and return expectation values of NN spin exchange and components of spin vectors
    """
    start_obs = time.time()
    #rho_h1= rho_2x2_h1_chunk(A,Cs,Ts)

    #reorder Cs,Ts to evaluate v1 (v4)
    #reoder = [3, 0, 1, 2] 
    #Csv1 = [Cs[i] for i in reoder]#[C4, C1, C2, C3]
    #Tsv1 = [Ts[i] for i in reoder]#[T4, T1, T2, T3]
    #Av1 = A.permute(0, 2, 3, 4, 1)  # rotate A to ldru
    #rho_v1 = rho_2x2_h1_chunk(Av1,Csv1,Tsv1)

    #reorder Cs,Ts to evaluate h2 (h3)
    reoder = [2, 3, 0, 1]
    Csh2 = [Cs[i] for i in reoder] #[C3, C4, C1, C2]
    Tsh2 = [Ts[i] for i in reoder] #[T3, T4, T1, T2]
    Ah2 = A.permute(0, 3, 4, 1, 2)  # rotate A to drul
    #rho_h2 = rho_2x2_h1_chunk_old(Ah2,Csh2,Tsh2)
    rho_h2 = checkpoint(rho_2x2_h1_chunk_old, Ah2, Csh2, Tsh2, use_reentrant=False)

    #reorder Cs,Ts to evaluate v2 (v2)
    reoder = [1, 2, 3, 0]
    Csv2 = [Cs[i] for i in reoder] #[C2, C3, C4, C1]
    Tsv2 = [Ts[i] for i in reoder] #[T2, T3, T4, T1]
    Av2 = A.permute(0, 4, 1, 2, 3)  # rotate A to ruld
    #rho_v2 = rho_2x2_h1_chunk_old(Av2,Csv2,Tsv2)
    rho_v2 = checkpoint(rho_2x2_h1_chunk_old, Av2, Csv2, Tsv2, use_reentrant=False)

    #evaluate diagonal bond
    #rho_diag = rho_2x2_diag_chunk_old(A,Cs,Ts)
    rho_diag = checkpoint(rho_2x2_diag_chunk_old, A, Cs, Ts, use_reentrant=False)
    
    #rotation matrix for 120 spiral order
    #rot=expm(i*2*pi/3*SIGMAY/2);
    theta = 2 * torch.pi / 3.0   # 120 degrees
    u = R_y(theta).real

  
    #eh1 = einsum('ijab,xj,axiy,yb',rho_h1,u,SS_op,u)
    #ev1 = einsum('ijab,xj,axiy,yb',rho_v1,u,SS_op,u)
    #ediag = einsum('ijab,xa,xbyj,yi',rho_diag,u,SS_op,u)

    op_AB, op_BA, R,op_AC,op_BC,op_CB = op_heistriang_unif(device=device)


    #eh1 = einsum('ijab, ijab',rho_h1,op_AB)
    #ev1 = einsum('ijab, ijab',rho_v1,op_BC)
    #ev1 = einsum('ijab, ijab',rho_v1,op_AB)
    eh2 = einsum('ijab, ijab',rho_h2,op_AB)
    #ev2 = einsum('ijab, ijab',rho_v2,op_AC)
    ev2 = einsum('ijab, ijab',rho_v2,op_AB)
    ediag = einsum('ijab,ijab',rho_diag,op_AB)
    #ediag2 = einsum('ijab,ijab',rho_diag,op_BA)


    #e= (eh1 + ev1 + ediag )/3
    #
    e = (eh2 + ev2 + ediag )/3
    #print(f"eh1: {eh1*3}, ev1:{ev1*3}, ediag: {ediag2*3}")
    vprint(f"eh2: {eh2*3}, ev2:{ev2*3}, ediag: {ediag*3}")
    vprint(f"Total energy per site: {e*3}")
    m = einsum('ijaj,xai->x',rho_h2,S.real)
    end_obs = time.time()
    vprint("Time taken for observables:", end_obs - start_obs)
    return e, m

'''
#batched version of enlarged corner tensor
def enlarged_C_dl(As,Cs,Ts):
    r"""
    Build enlarged corner tensor
    
        C----1 1(0)---T--2(1) = C'==2,7
        0          3(2)4(3)     ||
        0(1)          3(0)      4,6
        T--5(2) 5(1)--A--7(3)
        --15(3)   
        14(0)          6(2) 

    Parameters:
        Tr: tensor on the right to the corner
        Tl: tensor on the left to the corner
        As: list of A tensors, each rotated by 90 degrees, {A1, A2, A3, A4}
        A1:uldr  A2:ruld A3:drul A4:ldru
        batched dimension: labeled with 31
    """
    #C_n = einsum(C,(0,1),T,(1,2,3),(0,2,3)) this step should be done in enlarged_C_QR
    #and get back from reshaping
    # C@Tr (Ts = Tr = [T1, T2, T3, T4] by default)
    CTs = einsum(Cs,(31,0,1),Ts,(31,1,2,3,4),(31,0,3,4,2))
    # reorder Ts to [T4, T1, T2, T3] = Tl 
    new_order = [3, 0, 1, 2]
    Ts = Ts[new_order]
    C_ns = einsum(CTs,(31,0,3,4,2),Ts,(31,14,0,5,15),(31,14,5,15,3,4,2))

    #contract with A
    C_ns = einsum(C_ns,(31,14,5,15,3,4,2),As,(31,11,3,5,6,7),(31,14,15,11,6,7,4,2))
    #contraction with Ad
    C_ns = einsum(C_ns,(31,14,15,11,6,7,4,2),As.conj(),(31,11,4,15,10,13),(31,14,6,10,2,7,13))




    return C_ns
'''
