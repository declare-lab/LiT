"""Process-local optimization for large merged LiT budgets; no weight/support change."""
import torch

def install():
    from slime.backends.megatron_utils.delta_rl import FixedSparseDelta
    previous=FixedSparseDelta.prepare
    @torch.no_grad()
    def prepare(self):
        if self.execution!='merged':return previous(self)
        idx=self.linear_indices
        assert idx.dtype==torch.int32 and idx.numel()==self.values.numel()>0
        assert idx[0]>=0 and idx[-1]<self.n_in*self.n_out
        assert torch.all(idx[1:]>idx[:-1])
        # Merged forward/backward uses only linear_indices. CSR/CSC buffers
        # belong to separate/adapter execution, and cost 12 bytes per coordinate.
        for key in ['csr_row_ptr','csc_order','csc_col_ptr','csr_cols','csc_rows']:
            setattr(self,key,torch.empty(0,device=idx.device,dtype=torch.int32))
        self.ready=True
    FixedSparseDelta.prepare=prepare


def verify_gradients():
    from slime.utils.delta_rl import selected_weight_grad
    generator=torch.Generator(device='cuda').manual_seed(42)
    x=torch.randn((128,128),device='cuda',dtype=torch.bfloat16,generator=generator)
    dy=torch.randn((128,96),device='cuda',dtype=torch.bfloat16,generator=generator)
    idx=torch.randperm(96*128,device='cuda',generator=generator)[:6000].sort().values.to(torch.int32)
    values=[]
    for backend in ['compact-h2','dense-gather']:
        v=torch.zeros(len(idx),device='cuda',dtype=torch.bfloat16,requires_grad=True)
        z=selected_weight_grad(torch.zeros_like(dy),x,v,idx,backend)
        z.backward(dy);values.append(v.grad.float())
    ref=(dy.float().T@x.float()).view(-1)[idx.long()]
    relative=[float(torch.linalg.vector_norm(v-ref)/torch.linalg.vector_norm(ref)) for v in values]
    assert max(relative)<.006,relative
    return dict(compact_relative_error=relative[0],dense_gather_relative_error=relative[1],tolerance=.006)
