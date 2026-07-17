r'''symmetry operations for tensor network states
This module provides functions to apply various symmetry operations
to tensor network states represented as tensors.
potentially further expand this module to include more symmetry operations
e.g. abelian symmetry operations like U(1) or SU(2) symmetries to be added as classes

'''

from torch import einsum
import torch
from utils import device


#rotation by 90 degrees on local tensor virtual indices
def rot_90(a):
    a = einsum('suldr->sldru',a)
    return a

def diag_reflection(a):
    a = einsum('suldr->slurd',a)
    return a

def vertical_reflection(a):
    a = einsum('suldr->surdl',a)
    return a
def horizontal_reflection(a):
    a = einsum('suldr->sdlur',a)
    return a

def diag_reflection_NE(a):
    """Reflection along the NE diagonal (y=x): swaps u↔r and l↔d.
    Compatible with triangular Heisenberg where the diagonal bond is along ↗."""
    return einsum('suldr->srdlu', a)

def make_diag_refl_tri(a):
    """Project tensor onto the NE diagonal reflection symmetry.
    For the triangular Heisenberg model: h2↔v2 bonds swap, diagonal (↗) bond is preserved.
    Incompatible with 90° C4v rotation — use instead of make_c4v_symm_A1_v2."""
    return (a + diag_reflection_NE(a)) / 2


def make_c4v_symm_A1_v2(a):
    a = (a + rot_90(a))/2
    a = (a + horizontal_reflection(a))/2
    a = (a + vertical_reflection(a))/2
    #a = (a + diag_reflection(a))/2
    return a



def testc4vsym(a):

    print("differece of a and a rotated by 90 degrees", torch.norm(a - rot_90(a)))
    print("differece of a and a reflected by diagonal", torch.norm(a - diag_reflection(a)))
    print("differece of a and a reflected by vertical", torch.norm(a - vertical_reflection(a)))
    print("differece of a and a reflected by horizontal", torch.norm(a - horizontal_reflection(a)))
    print("differece of a and a rotated by 180 degrees", torch.norm(a - rot_90(rot_90(a))))
    print("differece of a and a rotated by 270 degrees", torch.norm(a - rot_90(rot_90(rot_90(a)))))
    print("differece of a and a rotated by 90 and refelction ", torch.norm(a - rot_90(horizontal_reflection(a))))
    print("norm of a", torch.norm(a))
    #print("a", a)
    
    
    return a

