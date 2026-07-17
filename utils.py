# utility module
import torch
import os

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Diagnostic printing is gated behind ctm.log_diagnostics (wired up by
# run_optimization.py); SI_CTMRG_VERBOSE=1 forces it on for ad-hoc scripts.
VERBOSE = os.environ.get("SI_CTMRG_VERBOSE", "") not in ("", "0", "false", "False")


def set_verbose(flag):
    global VERBOSE
    VERBOSE = VERBOSE or bool(flag)


def vprint(*args, **kwargs):
    if VERBOSE:
        print(*args, **kwargs)


def expand_tensor_zero_padding(a, target_dim=7,device=device):
    """Expands a tensor from (2,3,3,3,3) to (2,7,7,7,7) using zero-padding"""
    new_shape = (a.shape[0], target_dim, target_dim, target_dim, target_dim)
    a_expanded = torch.zeros(new_shape, dtype=a.dtype, device=device)
    
    # Place the original tensor in the top-left corner
    a_expanded[:, :a.shape[1], :a.shape[2], :a.shape[3], :a.shape[4]] = a

    return a_expanded



def get_unique_filename(base_name, extension=".pt"):
    """
    Generate a unique filename by adding an index if the file already exists.
    Example: results_chi100_D6.pt, results_chi100_D6_1.pt, results_chi100_D6_2.pt, ...
    """
    filename = f"{base_name}{extension}"
    counter = 1
    while os.path.exists(filename):
        filename = f"{base_name}_{counter}{extension}"
        counter += 1
    return filename


import time
import torch

class SegmentTimer:
    """GPU+CPU friendly segment timer."""
    def __init__(self, device: torch.device):
        self.use_cuda = (device.type == "cuda") and torch.cuda.is_available()
        self._starts = {}
        self._ends = {}
        self._cpu_starts = {}
        self._cpu_ends = {}

    def start(self, name: str):
        if self.use_cuda:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)  # end placeholder
            s.record()
            self._starts[name] = s
            self._ends[name] = e
        else:
            self._cpu_starts[name] = time.perf_counter()

    def stop(self, name: str):
        if self.use_cuda:
            self._ends[name].record()
        else:
            self._cpu_ends[name] = time.perf_counter()


    def elapsed_s(self, name: str) -> float:
        """Elapsed time in seconds (preferred)."""
        if self.use_cuda:
            torch.cuda.synchronize()  # make sure events finished
            # elapsed_time returns milliseconds
            ms = float(self._starts[name].elapsed_time(self._ends[name]))
            return ms / 1000.0
        else:
            return float(self._cpu_ends[name] - self._cpu_starts[name])

    def elapsed_ms(self, name: str) -> float:
        if self.use_cuda:
            torch.cuda.synchronize()  # ensure all recorded events are done
            return float(self._starts[name].elapsed_time(self._ends[name]))  # ms
        else:
            return float(self._cpu_ends[name] - self._cpu_starts[name]) * 1000.0  # ms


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