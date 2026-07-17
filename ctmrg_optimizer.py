r"""CTMRG Optimizer for Tensor Networks with Automatic Differentiation - GPU version for benchmark"""

from QRCTM import  ctm_iter_QR_fxpt, ctmrg_dl, ctm_iter_QR
#from ctmrg_QR_dl_AD_lbfgshook_v2 import ctmrg_dl, ctmrg_dl_eigh, ctm_iter_QR
import torch
import os
import time
from ops import a_grad_fxpt, a_grad_fxpt_GPU
from torch.utils.checkpoint import checkpoint as checkpoint_fn

#from CTM_benchmark_ckpt import CTM
#from CTM_benchmark_ckpt_fxpt_test_clean import CTM  
#from CTM_benchmark_derk_triHeis import CTM
#from CTM_benchmark_mem_eco_copy import CTM
#from CTM_benchmark_ckpt_CT_test_v3 import CTM
#from CTM_all_direction_recycleXY import CTM
from generic_obs import observables_2x2 , observables_tri_Heisenberg, observables_tri_Heisenberg_chunk


from utils import expand_tensor_zero_padding, SegmentTimer, vprint

from lbfgs_with_hook import LBFGSwithHook
from collections import deque

transpose = torch.permute

from ctm_onesite import CTM



class CTMRGOptimizer_generic_recycle:
    def __init__(self, a0, chi, proj_method, oversampling_p, optimizer_cls=torch.optim.LBFGS, optimizer_kwargs=None, checkpoint_file=None,use_checkpoint=False,use_chunkeinsum=False,ctm_max_iter=14,init_ctm_iter=2,**kwargs):
        self.a0 = a0  # The tensor to be optimized
        self.chi = chi
        self.Crecycle, self.Trecycle = None, None  # Permanent recycle
        self.Crecycle_fixed, self.Trecycle_fixed = None, None  # Fixed for current line search
        self.Xsrecycle, self.Ysrecycle = None, None  # effectively initial random Xs and Ys
        self.elist = []  # Energy history
        self.C_list = []  # Corner spectrum history
        self.Eiter_list = []  # Energy history at iteration step
        self.time_list = []  # Accumulated time per iteration
        self.eval_list = [] #number of evaluation considering linesearch
        self.forward_time_list = []  # Stores forward pass times
        self.backward_time_list = []  # Stores backward pass times
        self.newshape = a0.shape
        self.use_checkpoint = use_checkpoint
        self.use_chunkeinsum = use_chunkeinsum
        self.ctm_max_iter = ctm_max_iter
        self.init_ctm_iter = init_ctm_iter
        self.recy_count = 0 
        #self.callback = None
        #define callback funciton
        #self.callback = self.recycle_CT
        self.sgd_warmup = torch.optim.SGD([self.a0], lr=1e-2, momentum=0.9)  # or Adam if preferred
        self.warmup_steps = 0
        self.grad_queue = deque(maxlen=2)  # Automatically keeps only last 2
        self.checkpoint_file = checkpoint_file
        self.proj_method = proj_method
        self.oversampling_p = oversampling_p
        self.use_T_chunkeinsum = kwargs.get('use_T_chunkeinsum', False)
        self.subspace_tol = float(kwargs.get('subspace_tol', 1e-3))
        


        # Setup optimizer
        if optimizer_kwargs is None:
            #optimizer_kwargs = dict(lr=1, max_iter=1, tolerance_grad=1e-7, tolerance_change=1e-6, history_size=30,line_search_fn= None)
            #
            #optimizer_kwargs = dict(lr=0.2, max_iter=3, tolerance_grad=1e-12, tolerance_change=1e-10, history_size=300,line_search_fn="strong_wolfe")#tolerance change should agree with the tolerance for opt iteration otherwise no point
            #optimizer_kwargs = dict(lr=0.2, max_iter=6, tolerance_grad=1e-7, tolerance_change=1e-8, history_size=300,line_search_fn="strong_wolfe")#tolerance change should agree with the tolerance for opt iteration otherwise no point
            #optimizer_kwargs = dict(lr=0.2, max_iter=3, tolerance_grad=1e-12, tolerance_change=1e-10, history_size=300,line_search_fn="strong_wolfe")
            optimizer_kwargs = dict(lr=0.2, max_iter=870 , tolerance_grad=1e-13, tolerance_change=1e-14, history_size=1000,line_search_fn="strong_wolfe",step_callback=self.recycle_CT)#tolerance change should agree with the tolerance for opt iteration otherwise no point


        self.optimizer = optimizer_cls([self.a0], **optimizer_kwargs)

        # With a step_callback (recycle path) the closure defers its energy line to
        # recycle_CT, so line-search trial evaluations are not printed.
        self._defer_closure_print = optimizer_kwargs.get("step_callback") is not None
        self._pending_report = None
        self._step_no = 0
        self._evals_at_last_step = 0

        print(optimizer_kwargs)


        # Load checkpoint if provided
        if checkpoint_file and os.path.exists(checkpoint_file):
            self.load_checkpoint(checkpoint_file, optimizer_cls, optimizer_kwargs)
            
            print("loaded checkpoint")
            print(f"checkpoint_file:{checkpoint_file}")
        else:
            print("no checkpoint loaded")

    def load_checkpoint(self, filename, optimizer_cls=torch.optim.LBFGS, optimizer_kwargs=None):
        """Load optimizer state from a checkpoint file."""
       
        checkpoint = torch.load(filename, map_location=torch.device('cpu'))

        # Reload the optimized tensor and enable gradient tracking
        self.a0 = checkpoint["optimized_tensor"]
        self.a0 = torch.nn.Parameter(self.a0.detach().contiguous())
        if self.a0.device.type == 'cpu':
            # Move to GPU if available
            self.a0 = self.a0.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        #self.a0 = torch.asarray(load_from_pepstorch_json_dense("j1j2_ipeps_states/single-site_pg-C4v-A1/j20.5/state_1s_A1_j20.5_D5_chi_opt100.json"))
        #print("loading j1j2_ipeps_states/single-site_pg-C4v-A1/j20.5/state_1s_A1_j20.5_D5_chi_opt100.json")

        #Dramp for larger D, for larger D mixed random state with the loaded smaller D
        if self.a0.shape != self.newshape:

            with torch.no_grad():
                #randa = initial_C4v_a(self.newshape[1],load_from_file=False,seed=11)
                #a = expand_tensor_zero_padding(a, target_dim=7) + b*0.05

                randa = torch.randn(self.newshape, dtype=self.a0.dtype, device=self.a0.device)
                
                print("self.a0.shape",self.a0.shape)
                self.a0 = expand_tensor_zero_padding(self.a0, target_dim=self.newshape[1]) + randa*0.025
            self.a0.requires_grad_(True)  # Ensure gradients are tracked
            print("Size not equal (Dramping), expand with random noise")

            self.optimizer = optimizer_cls([self.a0], **optimizer_kwargs)
            #self.warmup_steps = 10
            
            
        
        else:
            



            #a0 = checkpoint.get("optimized_tensor", None)
            # Restore optimized tensor
            #self.a0 = checkpoint.get("optimized_tensor", self.a0)
            #self.a0.requires_grad_(True)  # Ensure gradients are tracked
            #self.a0.grad = checkpoint["gradient of a"]
            self.a0 = torch.nn.Parameter(self.a0.detach().contiguous())
            self.optimizer = optimizer_cls([self.a0], **optimizer_kwargs)
            
            # Restore optimizer state
            if "optimizer_state" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state"])
                print("using load_state_dict")

                # Ensure LBFGS tracks the correct parameter
                for param_group in self.optimizer.param_groups:
                    param_group["params"] = [self.a0]
                    param_group["tolerance_change"] = 1e-19 
                    param_group["tolerance_grad"] = 1e-18    
            
            #print("checkpoint loaded for optimizer_state", checkpoint["optimizer_state"])

            print(f"Loaded checkpoint from {filename}")
            #print("a0:", self.a0)
            #print("grad of a0:", self.a0.grad)
            print("Requires Grad:", self.a0.requires_grad)  # Should print True
            print("Optimizer parameters match:", self.optimizer.param_groups[0]["params"][0] is self.a0)


    def initial_Env(self):
        """Initial environment"""
        # Call CTMRG to get initial environment
        #C, T = ctmrg_dl_eigh(self.a0, self.Crecycle, self.Trecycle, self.chi, ctm_max_iter=1, callback=None)
        # warm up with the QR protocol
        #C, T = ctmrg_dl(self.a0, C, T, self.chi, ctm_max_iter=26, init_ctm_iter=1, callback=None)
        ctm = CTM(self.chi, self.a0, self.a0.shape[1], Cs= self.Crecycle, Ts= self.Trecycle, projector_method = 'svd',ctm_max_iter=2) # Initialize CTM with svd
        #C , T, *_  = ctm.run(self.chi, self.a0.shape[1])
        C , T, Xs, Ys  = ctm.run(self.chi, self.a0.shape[1])
        
        self.Crecycle = C
        self.Trecycle = T

        print("doing Env initialization and done")



    def warmup(self):
        print(f"\n=== Warming up using SGD for {self.warmup_steps} steps ===")
        for i in range(self.warmup_steps):
            self.sgd_warmup.zero_grad()
            e, m, C, T = self.obj(self.a0)  # No recycling
            e.backward()
            self.sgd_warmup.step()

            self.elist.append(e.detach())
            self.energy = e.clone().detach()

            self.Eiter_list.append(self.elist[-1].clone().detach())#storing accepted energy



            print(f"[SGD Warmup {i+1}/{self.warmup_steps}] Energy: {e.item():.8f}")


       
            


    def obj(self,A, chi, D,Csrecycle,Tsrecycle, Xsrecycle, Ysrecycle, proj_method):

        #A = make_c4v_symm_A1(A)  # Ensure A is symmetric C4v
        #vertical symmetry
        #A = (A+ A.permute(0, 3, 2, 1, 4)) / 2
        #horizontal symmetry
        #A = (A + A.permute(0, 1, 4, 3, 2)) / 2
        with torch.no_grad():
            s = A.abs().amax()
            if s > 0:
                A /= s

        vprint(f"check if Xsreycle and Ysrecycle are None: {Xsrecycle is None}, {Ysrecycle is None}")
        ctm = CTM(chi, A, D, Cs= Csrecycle, Ts= Tsrecycle, Xs=Xsrecycle,Ys=Ysrecycle, projector_method = proj_method, oversampling_p=self.oversampling_p, ctm_max_iter=self.ctm_max_iter,use_checkpoint=self.use_checkpoint,subspace_tol=self.subspace_tol) 
        # Initial run without gradient

            
        Cs, Ts, Xs, Ys  = ctm.run(chi, D)

        # reshape each T: (..., a, b) -> (..., a*b)
        #Ts = [T.reshape(*T.shape[:-2], -1) for T in Ts]



        #e, m = observables_2x2(A, Cs, Ts)

        #e, m = observables_tri_Heisenberg(A,Cs,Ts)

        if self.use_chunkeinsum:
            vprint("using chunkeinsum for obs")
            e, m = observables_tri_Heisenberg_chunk(A,Cs,Ts)
        else:
            e, m = observables_tri_Heisenberg(A,Cs,Ts)


        #J1 = 1.0  # Example coupling constant for J1
        #J2 = 0.0


        
        #e,m = observablesJ1J2(A,C,T,J1,J2)
        return e, m, Cs, Ts, Xs, Ys

    def closure(self):
        """Closure for LBFGS"""
        self.optimizer.zero_grad()


        device = self.a0.device
        timer = SegmentTimer(device)

    

        # Forward pass timing
        timer.start("fwd")
        e, m, Cs, Ts, Xs, Ys = self.obj( self.a0, self.chi, self.a0.shape[1], self.Crecycle_fixed, self.Trecycle_fixed, self.Xsrecycle_fixed, self.Ysrecycle_fixed, self.proj_method)
        timer.stop("fwd")


        # Backward pass timing
        timer.start("bwd")
        vprint("Loss requires_grad:", e.requires_grad)  # Should print True
        #print("e,C,T requires grad",e.requires_grad,Cs.requires_grad,Ts.requires_grad)

        e.backward()  # Backpropagate only through e (energy)
        timer.stop("bwd")

        # Synchronize and compute time
        fwd_s = timer.elapsed_s("fwd")
        bwd_s = timer.elapsed_s("bwd")
        vprint(f"Forward: {fwd_s:.3f} s | Backward: {bwd_s:.3f} s")

        self.forward_time_list.append(fwd_s)
        self.backward_time_list.append(bwd_s)

        self.last_C, self.last_T = Cs, Ts  # Store latest for potential recycling
        self.last_Xs, self.last_Ys = Xs, Ys
        self.energy = e.clone().detach()
        #self.Crecycle_fixed, self.Trecycle_fixed = self.last_C.detach(), self.last_T.detach()

        # Track observables and energy
        self.elist.append(e.clone().detach())
        self.C_list.append(Cs[0].diag().clone().detach())


        # Increment evaluation counter for line search
        self.eval_counter += 1

        # report observables
        try:
            g = self.a0.grad.reshape(-1)
            m_str = ", ".join(f"{v:.6f}" for v in m.detach().flatten().tolist())
            gnorm = torch.linalg.norm(g).item()
            ginf = torch.linalg.norm(g, ord=float('inf')).item()
            if self._defer_closure_print:
                # line-search trials print nothing; recycle_CT prints the accepted step
                self._pending_report = (e.item(), m_str, gnorm, ginf)
            else:
                print(f"{e.item()},{e.item()*3}, m=[{m_str}], "
                      f"|grad|={gnorm:.3e}, |grad|_inf={ginf:.3e}")
        except Exception as error:
            print(f"energy: {e}")
            print(f"Error in reporting observables: {error}")

        
        return e


    def recycle_CT(self):
        if self._pending_report is not None:
            e_bond, m_str, gnorm, ginf = self._pending_report
            self._step_no += 1
            evals = self.eval_counter - self._evals_at_last_step
            self._evals_at_last_step = self.eval_counter
            print(f"\n--- Optimization Iteration {self._step_no} ---")
            print(f"E/site={e_bond*3:+.10f}   E/bond={e_bond:+.10f}   "
                  f"m=[{m_str}]   |grad|={gnorm:.3e}   ls-evals={evals}")
            self._pending_report = None
        self.Eiter_list.append(self.elist[-1].clone().detach())#storing accepted energy
        # Store number of evaluations (line search calls) for this iteration
        self.eval_list.append(self.eval_counter)
        self.recystep=0
        c1=-1

        self.grad_queue.append(self.a0.grad.detach().clone())
        prev_grad_norm =torch.linalg.norm(self.grad_queue[0].reshape(-1))
        curr_grad_norm =torch.linalg.norm(self.a0.grad.reshape(-1))

        expected_decrease = -c1 * prev_grad_norm
        #expected_decrease = -1e-6

        

    
        if len(self.Eiter_list) < 2 or self.Eiter_list[-1] - self.Eiter_list[-2] <expected_decrease or curr_grad_norm > 5e-5:

            

            #when new energy is lower reward with this environment 
            # Update recycle CT
            if self.recy_count < 0:
                #self.Crecycle_fixed, self.Trecycle_fixed = self.Crecycle, self.Trecycle
                vprint("not using recycling callback")
                vprint(f"the accepted e (Energy) {self.energy:.8f}")
                #set recycling every few steps
                self.recy_count += 1
            else:
                self.Crecycle = self.Crecycle_fixed 
                self.Trecycle = self.Trecycle_fixed 


                # Update only if accepted
                with torch.no_grad():
                    #self.Crecycle = [t.detach().clone().contiguous() for t in self.last_C]
                    #self.Trecycle = [t.detach().clone().contiguous() for t in self.last_T] #original version that is actually not updating
                    self.Crecycle_fixed = [t.detach().clone().contiguous() for t in self.last_C]
                    self.Trecycle_fixed = [t.detach().clone().contiguous() for t in self.last_T]

                    #if not none, update Xs and Ys as well

                    if self.last_Xs[0] is not None and self.last_Ys[0] is not None:
                        self.Xsrecycle_fixed = [t.detach().clone().contiguous() for t in self.last_Xs]
                        self.Ysrecycle_fixed = [t.detach().clone().contiguous() for t in self.last_Ys]

                        vprint(f"updating recycle Xs and Ys with callback")


                vprint("updating recycle CT with callback")
                self.recy_count = 0  # Resetting count
        else:
            # Revert to previous recycle CT
            self.Crecycle_fixed = self.Crecycle
            self.Trecycle_fixed = self.Trecycle
            #self.Crecycle_fixed,self.Trecycle_fixed = init_random_product_CT(self.a0.clone().detach(),self.chi)
            #print("went back to rand init with callback")

            self.recy_count = 0  # Resetting count
            vprint("went back to earlier recycle CT with callback")
        try:
            vprint(f"the expected decrease in energy {expected_decrease:.8f},c1{c1:.4f}, and last decrease{self.Eiter_list[-1] - self.Eiter_list[-2]:.8f}")
        except:
            vprint(f"the expected decrease in energy {expected_decrease:.8f}")
        
    def step(self, max_opt_iter=30):
        """Run multiple optimization steps"""

        
        start_time = time.time()  # Record start time for whole optimization

        #warm up the environment
        with torch.no_grad():
            self.initial_Env()

        # Warm-up phase
        if self.warmup_steps > 0:
            self.warmup()

        
        for i in range(max_opt_iter):
            vprint(f"\n--- optimizer.step call {i + 1} ---")
            self.Crecycle_fixed, self.Trecycle_fixed = self.Crecycle, self.Trecycle
            self.Xsrecycle_fixed, self.Ysrecycle_fixed = self.Xsrecycle, self.Ysrecycle

            # Reset eval counter for this iteration
            self.eval_counter = 0
            self._evals_at_last_step = 0

            self.optimizer.step(self.closure)

            # Store number of evaluations (line search calls) for this iteration
            #self.eval_list.append(self.eval_counter)


            # Update only if accepted
            #self.Crecycle, self.Trecycle = self.last_C.detach(), self.last_T.detach()
            #self.Eiter_list.append(self.elist[-1].clone().detach())
            # Check for convergence over the last 10 steps
            if len(self.Eiter_list) >= 10:
                recent_changes = [
                    torch.abs(self.Eiter_list[-i] - self.Eiter_list[-i - 1])
                    for i in range(1, 10)
                ]
                if all(change < 1e-28 for change in recent_changes):
                    print("Early stopping: change in energy < 1e-8 for 10 consecutive steps.")
                    break


            # Accumulated time up to this step
            elapsed_time = time.time() - start_time
            self.time_list.append(elapsed_time)


    def get_results(self):
        """Return tracked results"""
        return self.elist, self.C_list, self.Eiter_list, self.time_list, self.eval_list, self.a0.detach(),self.forward_time_list,self.backward_time_list


    def get_results_full(self):
        """Return tracked results along with optimizer state"""
        return {
            "elist": self.elist,
            "C_list": self.C_list,
            "Eiter_list": self.Eiter_list,
            "time_list": self.time_list,
            "eval_list": self.eval_list,
            "optimized_tensor": self.a0.clone(),
            "forward_times": self.forward_time_list,
            "backward_times": self.backward_time_list,
            "optimizer_state": self.optimizer.state_dict(),  # Save optimizer state
            "gradient of a": self.a0.grad.clone(),
            "optimizer": self.optimizer,
            "checkpointfile": self.checkpoint_file
        }





'''reycling version of the above optimizer with Xs and Ys stored and used for CTM iterations, similar to the CTMRG with recycled Cs and Ts, and combined with implicit function theorem for gradient calculation'''

class CTMRGOptimizer_generic_recycle_fxpt:
    def __init__(self, a0, chi, proj_method, oversampling_p, optimizer_cls=torch.optim.LBFGS, optimizer_kwargs=None, checkpoint_file=None,use_checkpoint=False,use_chunkeinsum=False,ctm_max_iter=14,init_ctm_iter=2, **kwargs):
        self.a0 = a0  # The tensor to be optimized
        self.chi = chi
        self.Crecycle, self.Trecycle = None, None  # Permanent recycle
        self.Crecycle_fixed, self.Trecycle_fixed = None, None  # Fixed for current line search
        self.Xsrecycle, self.Ysrecycle = None, None  # effectively initial random Xs and Ys
        self.elist = []  # Energy history
        self.C_list = []  # Corner spectrum history
        self.Eiter_list = []  # Energy history at iteration step
        self.time_list = []  # Accumulated time per iteration
        self.eval_list = [] #number of evaluation considering linesearch
        self.forward_time_list = []  # Stores forward pass times
        self.backward_time_list = []  # Stores backward pass times
        self.newshape = a0.shape
        self.use_checkpoint = use_checkpoint
        self.use_chunkeinsum = use_chunkeinsum
        self.ctm_max_iter = ctm_max_iter
        self.init_ctm_iter = init_ctm_iter
        self.recy_count = 0 
        #self.callback = None
        #define callback funciton
        #self.callback = self.recycle_CT
        self.sgd_warmup = torch.optim.SGD([self.a0], lr=1e-2, momentum=0.9)  # or Adam if preferred
        self.warmup_steps = 0
        self.grad_queue = deque(maxlen=2)  # Automatically keeps only last 2
        self.checkpoint_file = checkpoint_file
        self.proj_method = proj_method
        self.oversampling_p = oversampling_p
        self.use_T_chunkeinsum = kwargs.get('use_T_chunkeinsum', False)
        self.subspace_tol = float(kwargs.get('subspace_tol', 1e-3))
        make_diag_refl = kwargs.get('make_diag_refl', False)
        if make_diag_refl:
            from sym import make_diag_refl_tri
            self._sym_proj = make_diag_refl_tri
        else:
            self._sym_proj = None
        self._use_env_sym = kwargs.get('use_diag_refl_sym', self._sym_proj is not None)


        # Setup optimizer
        if optimizer_kwargs is None:
            #optimizer_kwargs = dict(lr=1, max_iter=1, tolerance_grad=1e-7, tolerance_change=1e-6, history_size=30,line_search_fn= None)
            #
            #optimizer_kwargs = dict(lr=0.2, max_iter=3, tolerance_grad=1e-12, tolerance_change=1e-10, history_size=300,line_search_fn="strong_wolfe")#tolerance change should agree with the tolerance for opt iteration otherwise no point
            #optimizer_kwargs = dict(lr=0.2, max_iter=6, tolerance_grad=1e-7, tolerance_change=1e-8, history_size=300,line_search_fn="strong_wolfe")#tolerance change should agree with the tolerance for opt iteration otherwise no point
            #optimizer_kwargs = dict(lr=0.2, max_iter=3, tolerance_grad=1e-12, tolerance_change=1e-10, history_size=300,line_search_fn="strong_wolfe")
            optimizer_kwargs = dict(lr=0.2, max_iter=870 , tolerance_grad=1e-13, tolerance_change=1e-14, history_size=1000,line_search_fn="strong_wolfe",step_callback=self.recycle_CT)#tolerance change should agree with the tolerance for opt iteration otherwise no point


        self.optimizer = optimizer_cls([self.a0], **optimizer_kwargs)

        # With a step_callback (recycle path) the closure defers its energy line to
        # recycle_CT, so line-search trial evaluations are not printed.
        self._defer_closure_print = optimizer_kwargs.get("step_callback") is not None
        self._pending_report = None
        self._step_no = 0
        self._evals_at_last_step = 0

        print(optimizer_kwargs)


        # Load checkpoint if provided
        if checkpoint_file and os.path.exists(checkpoint_file):
            self.load_checkpoint(checkpoint_file, optimizer_cls, optimizer_kwargs)

            print("loaded checkpoint")
            print(f"checkpoint_file:{checkpoint_file}")
        else:
            print("no checkpoint loaded")

    def load_checkpoint(self, filename, optimizer_cls=torch.optim.LBFGS, optimizer_kwargs=None):
        """Load optimizer state from a checkpoint file."""

        checkpoint = torch.load(filename, map_location=torch.device('cpu'), weights_only=False)

        # Reload the optimized tensor and enable gradient tracking
        self.a0 = checkpoint["optimized_tensor"]
        self.a0 = torch.nn.Parameter(self.a0.detach().contiguous())
        if self.a0.device.type == 'cpu':
            # Move to GPU if available
            self.a0 = self.a0.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        #self.a0 = torch.asarray(load_from_pepstorch_json_dense("j1j2_ipeps_states/single-site_pg-C4v-A1/j20.5/state_1s_A1_j20.5_D5_chi_opt100.json"))
        #print("loading j1j2_ipeps_states/single-site_pg-C4v-A1/j20.5/state_1s_A1_j20.5_D5_chi_opt100.json")

        #Dramp for larger D, for larger D mixed random state with the loaded smaller D
        if self.a0.shape != self.newshape:

            with torch.no_grad():
                #randa = initial_C4v_a(self.newshape[1],load_from_file=False,seed=11)
                #a = expand_tensor_zero_padding(a, target_dim=7) + b*0.05

                randa = torch.randn(self.newshape, dtype=self.a0.dtype, device=self.a0.device)
                
                print("self.a0.shape",self.a0.shape)
                self.a0 = expand_tensor_zero_padding(self.a0, target_dim=self.newshape[1]) + randa*0.005 #randa*0.025
            #self.a0.requires_grad_(True)  # Ensure gradients are tracked
            self.a0 = torch.nn.Parameter(self.a0.detach().contiguous())
            print("Size not equal (Dramping), expand with random noise")

            self.optimizer = optimizer_cls([self.a0], **optimizer_kwargs)
            #self.warmup_steps = 10
            
            
        
        else:
            



            #a0 = checkpoint.get("optimized_tensor", None)
            # Restore optimized tensor
            #self.a0 = checkpoint.get("optimized_tensor", self.a0)
            #self.a0.requires_grad_(True)  # Ensure gradients are tracked
            #self.a0.grad = checkpoint["gradient of a"]
            self.a0 = torch.nn.Parameter(self.a0.detach().contiguous())
            self.optimizer = optimizer_cls([self.a0], **optimizer_kwargs)
            
            # Restore optimizer state
            if "optimizer_state" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer_state"])
                print("using load_state_dict")

                # Ensure LBFGS tracks the correct parameter
                for param_group in self.optimizer.param_groups:
                    param_group["params"] = [self.a0]
                    param_group["tolerance_change"] = 1e-19 
                    param_group["tolerance_grad"] = 1e-18    
            
            #print("checkpoint loaded for optimizer_state", checkpoint["optimizer_state"])

            print(f"Loaded checkpoint from {filename}")
            #print("a0:", self.a0)
            #print("grad of a0:", self.a0.grad)
            print("Requires Grad:", self.a0.requires_grad)  # Should print True
            print("Optimizer parameters match:", self.optimizer.param_groups[0]["params"][0] is self.a0)


    def initial_Env(self):
        """Initial environment"""
        # Call CTMRG to get initial environment
        #C, T = ctmrg_dl_eigh(self.a0, self.Crecycle, self.Trecycle, self.chi, ctm_max_iter=1, callback=None)
        # warm up with the QR protocol
        #C, T = ctmrg_dl(self.a0, C, T, self.chi, ctm_max_iter=26, init_ctm_iter=1, callback=None)
        ctm = CTM(self.chi, self.a0, self.a0.shape[1], Cs= self.Crecycle, Ts= self.Trecycle, projector_method = 'nystrom_iter_faster',ctm_max_iter=2) # Initialize CTM with svd
        #C , T, *_  = ctm.run(self.chi, self.a0.shape[1])
        C , T, Xs, Ys  = ctm.run(self.chi, self.a0.shape[1])
        
        self.Crecycle = C
        self.Trecycle = T

        print("doing Env initialization and done")



    def warmup(self):
        print(f"\n=== Warming up using SGD for {self.warmup_steps} steps ===")
        for i in range(self.warmup_steps):
            self.sgd_warmup.zero_grad()
            e, m, C, T = self.obj(self.a0)  # No recycling
            e.backward()
            self.sgd_warmup.step()

            self.elist.append(e.detach())
            self.energy = e.clone().detach()

            self.Eiter_list.append(self.elist[-1].clone().detach())#storing accepted energy



            print(f"[SGD Warmup {i+1}/{self.warmup_steps}] Energy: {e.item():.8f}")


       
            


    def obj(self,A, chi, D,Csrecycle,Tsrecycle, Xsrecycle, Ysrecycle, proj_method):

        #A = make_c4v_symm_A1(A)  # Ensure A is symmetric C4v
        #vertical symmetry
        #A = (A+ A.permute(0, 3, 2, 1, 4)) / 2
        #horizontal symmetry
        #A = (A + A.permute(0, 1, 4, 3, 2)) / 2
        if self._sym_proj is not None:
            A = self._sym_proj(A)
        with torch.no_grad():
            s = A.abs().amax()
            if s > 0:
                A /= s

        vprint(f"check if Xsreycle and Ysrecycle are None: {Xsrecycle is None}, {Ysrecycle is None}")
        ctm = CTM(chi, A, D, Cs= Csrecycle, Ts= Tsrecycle, Xs=Xsrecycle,Ys=Ysrecycle, projector_method = proj_method, oversampling_p=self.oversampling_p, ctm_max_iter=self.ctm_max_iter,use_checkpoint=self.use_checkpoint, use_diag_refl_sym=self._use_env_sym, subspace_tol=self.subspace_tol)
        # Initial run without gradient


        Cs, Ts, Xs, Ys  = ctm.run(chi, D)

        # reshape each T: (..., a, b) -> (..., a*b)
        #Ts = [T.reshape(*T.shape[:-2], -1) for T in Ts]



        #e, m = observables_2x2(A, Cs, Ts)

        e, m = observables_tri_Heisenberg(A,Cs,Ts)

        #J1 = 1.0  # Example coupling constant for J1
        #J2 = 0.0


        
        #e,m = observablesJ1J2(A,C,T,J1,J2)
        return e, m, Cs, Ts, Xs, Ys


    def fwd(self,A, chi, D,Csrecycle,Tsrecycle, Xsrecycle, Ysrecycle, proj_method):

        #A = make_c4v_symm_A1(A)  # Ensure A is symmetric C4v
        #vertical symmetry
        #A = (A+ A.permute(0, 3, 2, 1, 4)) / 2
        #horizontal symmetry
        #A = (A + A.permute(0, 1, 4, 3, 2)) / 2
        if self._sym_proj is not None:
            A = self._sym_proj(A)


        #forward pass to get Cs and Ts without gradient
        with torch.no_grad():
            s = A.abs().amax()
            if s > 0:
                A /= s

            vprint(f"check if Xsreycle and Ysrecycle are None: {Xsrecycle is None}, {Ysrecycle is None}")
            ctm = CTM(chi, A, D, Cs= Csrecycle, Ts= Tsrecycle, Xs=Xsrecycle,Ys=Ysrecycle, projector_method = proj_method, oversampling_p=self.oversampling_p, ctm_max_iter=self.ctm_max_iter,use_checkpoint=self.use_checkpoint, use_diag_refl_sym=self._use_env_sym, subspace_tol=self.subspace_tol)
            # Initial run without gradient


            Cs , Ts, Xs, Ys  = ctm.run(chi, D)
            #Cs , Ts, Xs, Ys  = ctm.CTM_iter_fxpt(chi, D)


            # reshape each T: (..., a, b) -> (..., a*b)
            #Ts = [T.reshape(*T.shape[:-2], -1) for T in Ts]



            #e, m = observables_2x2(A, Cs, Ts)

            #e, m = observables_tri_Heisenberg(A,Cs,Ts)

            #J1 = 1.0  # Example coupling constant for J1
            #J2 = 0.0

    
        
        #e,m = observablesJ1J2(A,C,T,J1,J2)
        return Cs, Ts, A, Xs, Ys

    def CTM_iter_fxpt(self,A, chi, D,Cs_init,Ts_init, proj_method,Xs,Ys):
        """Perform CTM iterations to fixed point and return Cs and Ts"""
        ctm = CTM(chi, A, D, Cs= Cs_init, Ts= Ts_init, projector_method = proj_method, oversampling_p=self.oversampling_p, ctm_max_iter=1,use_checkpoint=self.use_checkpoint,use_T_chunkeinsum=self.use_T_chunkeinsum, use_diag_refl_sym=self._use_env_sym, subspace_tol=self.subspace_tol)
        #assign initial Xs and Ys
        ctm.Xr, ctm.Xd, ctm.Xl, ctm.Xu = Xs
        ctm.Yr, ctm.Yd, ctm.Yl, ctm.Yu = Ys

        vprint(f"Xs requires_grad before fxpt:", [X.requires_grad for X in Xs])
        vprint(f"Ys requires_grad before fxpt:", [Y.requires_grad for Y in Ys])
        
        Cs_fxpt, Ts_fxpt,Xs_fxpt,Ys_fxpt  = ctm.CTM_iter_fxpt(chi, D) 


        # Check for convergence
        diff_C = [torch.norm(Cs_fxpt[i] - Cs_init[i]) for i in range(len(Cs_init))]
        diff_T = [torch.norm(Ts_fxpt[i] - Ts_init[i]) for i in range(len(Ts_init))]
        vprint(f"CTM fixed point iteration differences in C tensors: {diff_C}")
        vprint(f"CTM fixed point iteration differences in T tensors: {diff_T}")

        return Cs_fxpt, Ts_fxpt, Xs_fxpt, Ys_fxpt

    def closure(self):
        """Closure for LBFGS"""
        self.optimizer.zero_grad()


        device = self.a0.device
        timer = SegmentTimer(device)

    

        # Forward pass timing
        timer.start("fwd")
        Cs, Ts, a, Xs, Ys = self.fwd(self.a0, self.chi, self.a0.shape[1], self.Crecycle_fixed, self.Trecycle_fixed, self.Xsrecycle_fixed, self.Ysrecycle_fixed, self.proj_method)
        

        #fixed point iteration for obserable
        with torch.no_grad():
            vprint("Starting fixed point iteration for CTM tensors...")
            #ctm = CTM(chi, A, D, Cs= Cs, Ts= Ts, projector_method = self.proj_method, oversampling_p=self.oversampling_p, ctm_max_iter=1,use_checkpoint=self.use_checkpoint) 
            #Cs_fxpt_e , Ts_fxpt_e  = ctm.run(chi, D)
            Cs_fxpt_e, Ts_fxpt_e, _, _ = self.CTM_iter_fxpt(a, self.chi, self.a0.shape[1], Cs, Ts, self.proj_method,Xs,Ys)

        #Cs_fxpt_e.requires_grad = True  # Enable gradient tracking for the tensor
        for C in Cs_fxpt_e:
            C.requires_grad_(True)

        #Ts_fxpt_e.requires_grad = True  # Enable gradient tracking for the tensor
        for T in Ts_fxpt_e:
            T.requires_grad_(True)

        #convergence criteria for the fixed point iteration for Cs and Ts with Cs_fxpt and Ts_fxpt

        a_e = a.clone().detach()
        a_e.requires_grad = True

        
        if self.use_chunkeinsum:
            if self.use_checkpoint:
                vprint("using checkpointed chunkeinsum for obs")
                e, m = checkpoint_fn(observables_tri_Heisenberg_chunk, a_e,Cs_fxpt_e,Ts_fxpt_e, use_reentrant=False)
            else:

                e, m = observables_tri_Heisenberg_chunk(a_e,Cs_fxpt_e,Ts_fxpt_e)
                vprint("using chunkeinsum for obs")
        else:
            e, m = observables_tri_Heisenberg(a_e,Cs_fxpt_e,Ts_fxpt_e)


        timer.stop("fwd")


        # Backward pass timing
        timer.start("bwd")
        vprint("Loss requires_grad:", e.requires_grad)  # Should print True
        #print("e,C,T requires grad",e.requires_grad,Cs.requires_grad,Ts.requires_grad)

        #e.backward()  # Backpropagate only through e (energy)
        timer.start("grad_0")
        grad_0 = torch.autograd.grad(e, (a_e, *Cs_fxpt_e, *Ts_fxpt_e), retain_graph=False)
        timer.stop("grad_0")
        time_grad_0 = timer.elapsed_s("grad_0")
        vprint(f"time used for grad_0:{time_grad_0}")

        if self._use_env_sym:
            for idx in (0, 1, 3):          # C1, C2, C4 — independent
                Cs[idx].requires_grad_(True)
            for idx in (0, 3):             # T1, T4      — independent
                Ts[idx].requires_grad_(True)
        else:
            for C in Cs:
                C.requires_grad_(True)
            for T in Ts:
                T.requires_grad_(True)

        Cs_fxpt, Ts_fxpt, _, _ = self.CTM_iter_fxpt( a, self.chi, self.a0.shape[1], Cs, Ts, self.proj_method,Xs,Ys)
        #Cs_fxpt, Ts_fxpt, _, _ = checkpoint_fn(self.CTM_iter_fxpt, a, self.chi, self.a0.shape[1], Cs, Ts, self.proj_method,Xs,Ys,use_reentrant=False) #10-30 2025 this does not seem to make a difference
        for i in range(len(Cs)):
            vprint(f"Element-wise difference between C{i+1} and C_fxpt{i+1}:", torch.norm(Cs[i] - Cs_fxpt[i]).item())
        with torch.no_grad():
            vprint("Applying implicit function theorem for gradient computation...")
            self.a0.grad = a_grad_fxpt_GPU(a, Cs_fxpt, Ts_fxpt, Cs, Ts, grad_0, self.a0, self.ctm_max_iter, use_diag_refl_sym=self._use_env_sym).contiguous().detach()

        timer.stop("bwd")

        # Synchronize and compute time
        fwd_s = timer.elapsed_s("fwd")
        bwd_s = timer.elapsed_s("bwd")
        vprint(f"Forward: {fwd_s:.3f} s | Backward: {bwd_s:.3f} s")

        self.forward_time_list.append(fwd_s)
        self.backward_time_list.append(bwd_s)

        self.last_C, self.last_T = Cs, Ts  # Store latest for potential recycling
        self.last_Xs, self.last_Ys = Xs, Ys
        self.energy = e.clone().detach()
        #self.Crecycle_fixed, self.Trecycle_fixed = self.last_C.detach(), self.last_T.detach()

        # Track observables and energy
        self.elist.append(e.clone().detach())
        self.C_list.append(Cs[0].diag().clone().detach())


        # Increment evaluation counter for line search
        self.eval_counter += 1

        # report observables
        try:
            g = self.a0.grad.reshape(-1)
            m_str = ", ".join(f"{v:.6f}" for v in m.detach().flatten().tolist())
            gnorm = torch.linalg.norm(g).item()
            ginf = torch.linalg.norm(g, ord=float('inf')).item()
            if self._defer_closure_print:
                # line-search trials print nothing; recycle_CT prints the accepted step
                self._pending_report = (e.item(), m_str, gnorm, ginf)
            else:
                print(f"{e.item()},{e.item()*3}, m=[{m_str}], "
                      f"|grad|={gnorm:.3e}, |grad|_inf={ginf:.3e}")
        except Exception as error:
            print(f"energy: {e}")
            print(f"Error in reporting observables: {error}")

        
        return e


    def recycle_CT(self):
        if self._pending_report is not None:
            e_bond, m_str, gnorm, ginf = self._pending_report
            self._step_no += 1
            evals = self.eval_counter - self._evals_at_last_step
            self._evals_at_last_step = self.eval_counter
            print(f"\n--- Optimization Iteration {self._step_no} ---")
            print(f"E/site={e_bond*3:+.10f}   E/bond={e_bond:+.10f}   "
                  f"m=[{m_str}]   |grad|={gnorm:.3e}   ls-evals={evals}")
            self._pending_report = None
        self.Eiter_list.append(self.elist[-1].clone().detach())#storing accepted energy
        # Store number of evaluations (line search calls) for this iteration
        self.eval_list.append(self.eval_counter)
        self.recystep=0
        c1=-1

        self.grad_queue.append(self.a0.grad.detach().clone())
        prev_grad_norm =torch.linalg.norm(self.grad_queue[0].reshape(-1))
        curr_grad_norm =torch.linalg.norm(self.a0.grad.reshape(-1))

        expected_decrease = -c1 * prev_grad_norm
        #expected_decrease = -1e-6

        

    
        if len(self.Eiter_list) < 2 or self.Eiter_list[-1] - self.Eiter_list[-2] <expected_decrease or curr_grad_norm > 5e-5:

            

            #when new energy is lower reward with this environment 
            # Update recycle CT
            if self.recy_count < 0:
                #self.Crecycle_fixed, self.Trecycle_fixed = self.Crecycle, self.Trecycle
                vprint("not using recycling callback")
                vprint(f"the accepted e (Energy) {self.energy:.8f}")
                #set recycling every few steps
                self.recy_count += 1
            else:
                self.Crecycle = self.Crecycle_fixed 
                self.Trecycle = self.Trecycle_fixed 


                # Update only if accepted
                with torch.no_grad():
                    #self.Crecycle = [t.detach().clone().contiguous() for t in self.last_C]
                    #self.Trecycle = [t.detach().clone().contiguous() for t in self.last_T] #original version that is actually not updating
                    self.Crecycle_fixed = [t.detach().clone().contiguous() for t in self.last_C]
                    self.Trecycle_fixed = [t.detach().clone().contiguous() for t in self.last_T]

                    #if not none, update Xs and Ys as well

                    if self.last_Xs[0] is not None and self.last_Ys[0] is not None:
                        self.Xsrecycle_fixed = [t.detach().clone().contiguous() for t in self.last_Xs]
                        self.Ysrecycle_fixed = [t.detach().clone().contiguous() for t in self.last_Ys]

                        vprint(f"updating recycle Xs and Ys with callback")


                vprint("updating recycle CT with callback")
                self.recy_count = 0  # Resetting count
        else:
            # Revert to previous recycle CT
            self.Crecycle_fixed = self.Crecycle
            self.Trecycle_fixed = self.Trecycle
            #self.Crecycle_fixed,self.Trecycle_fixed = init_random_product_CT(self.a0.clone().detach(),self.chi)
            #print("went back to rand init with callback")

            self.recy_count = 0  # Resetting count
            vprint("went back to earlier recycle CT with callback")
        try:
            vprint(f"the expected decrease in energy {expected_decrease:.8f},c1{c1:.4f}, and last decrease{self.Eiter_list[-1] - self.Eiter_list[-2]:.8f}")
        except:
            vprint(f"the expected decrease in energy {expected_decrease:.8f}")
        
    def step(self, max_opt_iter=30):
        """Run multiple optimization steps"""

        
        start_time = time.time()  # Record start time for whole optimization

        #warm up the environment
        with torch.no_grad():
            self.initial_Env()

        # Warm-up phase
        if self.warmup_steps > 0:
            self.warmup()

        
        for i in range(max_opt_iter):
            vprint(f"\n--- optimizer.step call {i + 1} ---")
            self.Crecycle_fixed, self.Trecycle_fixed = self.Crecycle, self.Trecycle
            self.Xsrecycle_fixed, self.Ysrecycle_fixed = self.Xsrecycle, self.Ysrecycle

            # Reset eval counter for this iteration
            self.eval_counter = 0
            self._evals_at_last_step = 0

            self.optimizer.step(self.closure)

            # Store number of evaluations (line search calls) for this iteration
            #self.eval_list.append(self.eval_counter)


            # Update only if accepted
            #self.Crecycle, self.Trecycle = self.last_C.detach(), self.last_T.detach()
            #self.Eiter_list.append(self.elist[-1].clone().detach())
            # Check for convergence over the last 10 steps
            if len(self.Eiter_list) >= 10:
                recent_changes = [
                    torch.abs(self.Eiter_list[-i] - self.Eiter_list[-i - 1])
                    for i in range(1, 10)
                ]
                if all(change < 1e-28 for change in recent_changes):
                    print("Early stopping: change in energy < 1e-8 for 10 consecutive steps.")
                    break


            # Accumulated time up to this step
            elapsed_time = time.time() - start_time
            self.time_list.append(elapsed_time)


    def get_results(self):
        """Return tracked results"""
        return self.elist, self.C_list, self.Eiter_list, self.time_list, self.eval_list, self.a0.detach(),self.forward_time_list,self.backward_time_list


    def get_results_full(self):
        """Return tracked results along with optimizer state"""
        return {
            "elist": self.elist,
            "C_list": self.C_list,
            "Eiter_list": self.Eiter_list,
            "time_list": self.time_list,
            "eval_list": self.eval_list,
            "optimized_tensor": self.a0.clone().detach(),
            "forward_times": self.forward_time_list,
            "backward_times": self.backward_time_list,
            "optimizer_state": self.optimizer.state_dict(),  # Save optimizer state
            "gradient of a": self.a0.grad.clone(),
            "optimizer": self.optimizer,
            "checkpointfile": self.checkpoint_file
        }