"""
main script for running the CTMRG optimization on a J1J2 iPEPS state.
generic square-lattice iPEPS scheme
"""

import torch
from torch import einsum
from torch.linalg import eigvalsh
from ops import QR, SYMEIG, SVD
from sym import rot_90, make_c4v_symm_A1_v2, testc4vsym, vertical_reflection, horizontal_reflection
import time
from generic_obs import observables, observablesJ1J2, observables_unbatched, observables_2x2
from QRCTM import ctmrg_dl
from ctmrg_optimizer import CTMRGOptimizer_generic_recycle, CTMRGOptimizer_generic_recycle_fxpt

from lbfgs_with_hook import LBFGSwithHook

diag = torch.diag
argsort= lambda x: torch.sort(x, dim=- 1, descending=True, stable=False, out=None)[1]
transpose = torch.permute


#setting the correct float type for the tensors
torch.set_default_dtype(torch.float64)

#building initial tensor with c4v symmetry

def initial_C4v_a(D=4, load_from_file=True):
    if load_from_file:
        # Load fixed tensor
        a = torch.load('initial_tensor.pt', map_location=device)
        print("loading successfully")
        if a.shape[1] != D:
            raise ValueError(f"Tensor dimension mismatch: expected D={D}, but tensor has D={a.shape[1]}")
        return make_c4v_symm_A1_v2(a)
    else:
        # Generate random C4v-symmetric tensor
        torch.manual_seed(19) #seed 19 is problematic in optimization
        torch.manual_seed(20)
        print("initializing random not loading")
        a = torch.randn((2, D, D, D, D), device=device)
        a = make_c4v_symm_A1_v2(a)
        return a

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


if __name__ == "__main__":
    import os, sys
    from pathlib import Path
    import shutil
    import torch

    # --- config helpers ---
    from config import (
        load_yaml, select_device, select_dtype,
        ensure_dir, date_tag, time_tag_hms,
        render_filename_from_cfg, get_unique_filename
    )

    # --- load config & core settings ---
    # Accept an optional positional argument for the config file path.
    config_file = sys.argv[1] if len(sys.argv) > 1 else "config_default.yaml"
    cfg = load_yaml(config_file)

    import yaml as _yaml
    print("=" * 60)
    print(f"CONFIG FILE: {config_file}")
    print("=" * 60)
    print(_yaml.dump(cfg, default_flow_style=False, sort_keys=False), end="")
    print("=" * 60)

    from utils import set_verbose
    set_verbose(cfg.get("ctm", {}).get("log_diagnostics", False))

    device = select_device(cfg["experiment"]["device"])
    dtype  = select_dtype(cfg["experiment"]["dtype"])
    torch.set_default_dtype(dtype)
    torch.manual_seed(cfg["experiment"]["seed"])

    # --- directory layout: base dir -> date folder ---
    base_dir = Path(cfg["experiment"]["out_dir"])        # e.g. runs/j1j2-benchmark
    base_dir.mkdir(parents=True, exist_ok=True)
    run_dir = base_dir / date_tag()                      # e.g. runs/j1j2-benchmark/20251001
    run_dir.mkdir(parents=True, exist_ok=True)

    # --- snapshot the config with time-of-day in name ---
    if cfg["experiment"].get("save_config_snapshot", True):
        snapshot_name = f"config_{time_tag_hms()}.snapshot.yaml"
        shutil.copyfile(config_file, run_dir / snapshot_name)

    # --- import project deps (and make sure j1j2_ipeps_states is visible) ---
    if not any('j1j2_ipeps_states' in p for p in sys.path):
        sys.path.insert(1, os.path.join(os.getcwd(), 'j1j2_ipeps_states'))
    from ipeps_io import load_from_pepstorch_json_dense

    # --- model init (random or from file) ---
    D = int(cfg["model"]["D"])
    if cfg["model"]["A_init"] == "from_file" and cfg["model"]["A_file"]:
        # .pt files hold the A tensor directly (device-independent start, unlike
        # torch.randn whose streams differ between CPU and GPU for the same seed);
        # anything else goes through the peps-torch JSON loader.
        if str(cfg["model"]["A_file"]).endswith(".pt"):
            a = torch.load(cfg["model"]["A_file"], map_location="cpu", weights_only=True)
        else:
            a = torch.asarray(load_from_pepstorch_json_dense(cfg["model"]["A_file"]))
        a = a.to(device=device, dtype=dtype)
        if a.shape != (2, D, D, D, D):
            raise ValueError(f"A_file tensor shape {tuple(a.shape)} does not match model.D={D}")
        print("Initialized A from file:", cfg["model"]["A_file"])
    else:
        a = torch.randn((2, D, D, D, D), device=device, dtype=dtype)
        print("Initialized A randomly")
    
   #a = torch.load('tri_heis_unif_D4X80.pt', map_location=device)
   # with torch.no_grad():
   #     a = a.permute(0,2,3,4,1).contiguous()
    # optional symmetry
    if cfg["model"].get("make_c4v", False):
        from sym import make_c4v_symm_A1_v2
        a = make_c4v_symm_A1_v2(a)
    if cfg["model"].get("make_diag_refl", False):
        from sym import make_diag_refl_tri
        a = make_diag_refl_tri(a)

    # --- physics & CTM config ---
    chi = int(cfg["ctm"]["chi"])
    projector_method = cfg["ctm"]["projector_method"]
    ctm_max_iter = int(cfg["ctm"].get("max_iter", 100))   # mapped to optimizer/CTM if needed

    # Nyström oversampling p (optional/None)
    proj_cfg = cfg["ctm"].get("projector", {})
    p_default = proj_cfg.get("default", {}).get("p", None)
    p_over = proj_cfg.get(projector_method, {}).get("p", p_default)  # may be None

    # --- make tensor learnable ---
    a0 = a.requires_grad_(True)
    print("a0 requires_grad:", a0.requires_grad)

    # --- optimizer wrapper ---
    optcfg = cfg["optimizer"]

    # 1) Decide whether to let the class inject its own LBFGS defaults
    #    (this is important if you rely on its step_callback=self.recycle_CT).
    #    If you pass optimizer_kwargs=None, the optimizer class uses its own defaults,
    #    including the recycle step-callback.
    use_class_defaults = bool(optcfg.get("use_class_lbfgs_defaults_with_recycle", True))

    optimizer_kwargs = None
    if not use_class_defaults:
        # Build kwargs from config (NOTE: no step_callback here because we can't reference self)
        optimizer_kwargs = {
            "lr": optcfg.get("lr", 0.2),
            "max_iter": optcfg.get("max_iter", 870),
            "tolerance_grad": optcfg.get("tolerance_grad", 1e-13),
            "tolerance_change": optcfg.get("tolerance_change", 1e-14),
            "history_size": optcfg.get("history_size", 1000),
            "line_search_fn": optcfg.get("line_search_fn", "strong_wolfe"),
            # DO NOT set "step_callback" from main — the optimizer class adds recycle_CT if needed.
        }

    # 2) Oversampling p (positional in the constructor signature). None is OK.
    proj_cfg   = cfg["ctm"].get("projector", {})
    method     = cfg["ctm"]["projector_method"]

    p_default  = proj_cfg.get("default", {}).get("p", None)
    p_over     = proj_cfg.get(method, {}).get("p", p_default)  # may be None

    # 3) Checkpoint path (load only if user asked and file exists)
    checkpoint_file = None
    if cfg["io"].get("load_checkpoint", False):
        cp = cfg["io"].get("checkpoint_path")
        if cp and os.path.exists(cp):
            checkpoint_file = cp
        else:
            print("checkpoint_path non-exist")

    # 4) Select optimizer class: fixed-point backward vs. unrolled backward
    use_fxpt = bool(cfg["ctm"].get("use_fxpt", True))
    OptimizerCls = CTMRGOptimizer_generic_recycle_fxpt if use_fxpt else CTMRGOptimizer_generic_recycle
    print(f"[CONFIG] use_fxpt={use_fxpt} -> {OptimizerCls.__name__}")

    # Create the optimizer
    optimizer = OptimizerCls(
        a0,
        int(cfg["ctm"]["chi"]),
        method,                         # proj_method
        p_over,                         # oversampling_p (can be None)
        optimizer_cls=LBFGSwithHook,
        optimizer_kwargs=optimizer_kwargs,          # or None -> class default w/ recycle step_callback
        checkpoint_file=checkpoint_file,
        use_checkpoint=bool(cfg["ctm"].get("use_checkpoint", False)),
        use_chunkeinsum=bool(cfg["ctm"].get("use_chunkeinsum", False)),
        ctm_max_iter=int(cfg["ctm"].get("max_iter", 14)),
        init_ctm_iter=int(cfg["ctm"].get("init_ctm_iter", 2)),
        subspace_tol=float(cfg["ctm"].get("subspace_tol", 1e-3)),
        use_T_chunkeinsum=bool(cfg["ctm"].get("use_T_chunkeinsum", False)),
        make_diag_refl=bool(cfg["model"].get("make_diag_refl", False)),
        use_diag_refl_sym=bool(cfg["ctm"].get("use_diag_refl_sym", cfg["model"].get("make_diag_refl", False))),
    )


    # --- how many outer optimization steps to run ---
    max_opt_iter = int(cfg.get("run", {}).get("max_opt_iter", 1))
    optimizer.step(max_opt_iter)

    # --- collect results & save with templated, unique filename inside run_dir ---
    results = optimizer.get_results_full()

    # Prefer a results filename template if present; otherwise fall back to a sensible default
    results_tmpl = cfg["io"].get(
        "results_filename_template",
        "results_D{model.D}_chi{ctm.chi}_{ctm.projector_method}_j2{physics.J2}_ctmit{ctm.max_iter}.pt"
    )
    results_name = render_filename_from_cfg(results_tmpl, cfg)  # e.g. results_D5_chi36_nystrom_iter_j20_ctmit50.pt
    results_path = run_dir / results_name

    if cfg["io"].get("unique_naming", True):
        # get_unique_filename expects base *without* extension
        base_wo_ext = str(results_path.with_suffix(""))
        results_path = Path(get_unique_filename(base_wo_ext, extension=".pt"))
    else:
        results_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(results, str(results_path))
    print(f"[SAVE] Results saved to: {results_path}")

    # --- optionally also save a full checkpoint (tensor + optimizer state + config) ---
    if cfg["io"].get("save_full_checkpoint", True):
        # Use the main ckpt template if provided; else reuse results template but with different stem
        ckpt_tmpl = cfg["io"].get(
            "filename_template",
            "optimized_state_D{model.D}_chi{ctm.chi}_{ctm.projector_method}_j2{physics.J2}_ctmit{ctm.max_iter}.pt"
        )
        ckpt_name = render_filename_from_cfg(ckpt_tmpl, cfg)
        ckpt_path = run_dir / ckpt_name
        if cfg["io"].get("unique_naming", True):
            base_wo_ext = str(ckpt_path.with_suffix(""))
            ckpt_path = Path(get_unique_filename(base_wo_ext, extension=".pt"))
        else:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)

        full_ckpt = {
            "optimized_tensor": a0.detach().to("cpu"),
            "optimizer_state": getattr(optimizer, "optimizer", None).state_dict() if hasattr(optimizer, "optimizer") else None,
            "config": cfg,
        }
        torch.save(full_ckpt, str(ckpt_path))
        print(f"[SAVE] Checkpoint saved to: {ckpt_path}")

