"""Independent TRACE tasks: restore original base, new support/A, fresh Adam."""
import hashlib,math,os,random,json
from pathlib import Path
import torch
from scripts.local.continual.trace_persistent_actor import PersistentTraceActor
from scripts.local.domain_cl.resample import refresh,state_signature

def task_seeds():
    rng=random.Random(42)
    return [42]+[rng.randrange(1,2**31) for _ in range(7)]

class IndependentActor(PersistentTraceActor):
    def verify_export(self, export_path):
        """Check every HF tensor against the preceding round's saved merged weights."""
        from contextlib import ExitStack
        from safetensors import safe_open
        from slime.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect
        path = Path(export_path)
        index = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
        iterator = HfWeightIteratorDirect(
            args=self.args, model=self.model,
            model_name=type(self.hf_config).__name__.lower() if self.args.model_name is None else self.args.model_name,
            quantization_config=None, transform_ue8m0=False,
        )
        from scripts.local.tools.trace_compact_checkpoints import export_base
        from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers
        casts = {}
        original = path.resolve() == Path(self._original_base).resolve()
        seen = set()
        with ExitStack() as stack:
            files = {}
            for chunk in iterator.get_hf_weight_chunks(
                dict(named_params_and_buffers(self.args, self.model)), progress_desc='Verify resident merge'
            ):
                for name, tensor in chunk:
                    shard = index[name]
                    if shard not in files:
                        files[shard] = stack.enter_context(safe_open(str(path / shard), framework='pt', device='cpu'))
                    expected = files[shard].get_tensor(name)
                    actual = tensor.detach().cpu()
                    if original:
                        expected = export_base(expected, actual, name, casts)
                    assert actual.dtype == expected.dtype and torch.equal(actual, expected), name
                    seen.add(name)
        assert seen == {n for n in index if not n.startswith(('model.visual.', 'mtp.'))}
        return {'verified_text_tensors': len(seen), 'bitwise_equal_to_saved_export': True,
                'audited_base_export_casts': casts.get('export_dtype', {}),
                'comparison': 'original base in trainer export dtype' if original else 'saved export, no casts'}

    def capture_round_initialization(self):
        result=super().capture_round_initialization()
        self._independent_seen=set()
        return result

    @torch.no_grad()
    def begin_independent_task(self,k,folder,steps,test_path):
        from slime.backends.megatron_utils.lora import LowRankBranch
        from slime.backends.megatron_utils.delta_rl import sync_merged_delta_rl_weights
        seed=task_seeds()[k];method='lora' if self.args.lora_rank else 'delta'
        # Undo only the preceding task. LoRA never changed its frozen base;
        # merged-execution LiT must restore W0 at its OLD support first.
        for chunk in self.model:
            for module in chunk.modules():
                if method=='lora' and isinstance(module,LowRankBranch):module.B.zero_()
                a=getattr(module,'delta_rl',None)
                if method=='delta' and a is not None:
                    module.weight.data.view(-1)[a.linear_indices.long()]=a.base_values
                    a.values.zero_();a.sglang_layout=None
        if k:resampling=refresh(self.model,self.args,seed)
        else:resampling=None
        sync_merged_delta_rl_weights(self.args,self.model)
        signature=state_signature(self.model,method)
        assert signature['sha256'] not in self._independent_seen
        self._independent_seen.add(signature['sha256'])
        self.args.num_rollout=self.args.train_iters=self.args.lr_decay_iters=steps
        self.set_round_output(folder,self._original_base)
        os.environ['SLIME_SFT_TEST_DATA']=test_path
        if hasattr(self,'_sft_test_tasks'):del self._sft_test_tasks
        self._fixed_signature=self.signature()
        optimizer=self.reset_optimizer_only()
        # Verify every exported tensor, including frozen embeddings/head/norms,
        # equals the ORIGINAL base while the fresh adapter is zero.
        base_check=self.verify_export(self._original_base)
        count=sum(p.numel() for c in self.model for p in c.parameters() if p.requires_grad)
        assert count==int(os.environ['TRACE_EXPECTED_PARAMS'])
        signatures=[None]*torch.distributed.get_world_size()
        torch.distributed.all_gather_object(signatures,signature)
        assert all(s==signature for s in signatures)
        if torch.distributed.get_rank()==0:
            tensors={}
            for i,c in enumerate(self.model):
                for name,m in c.named_modules():
                    if method=='lora' and isinstance(m,LowRankBranch):
                        tensors[f'{i}/{name}.A']=m.A.detach().cpu().clone()
                        assert not torch.count_nonzero(m.B)
                    a=getattr(m,'delta_rl',None)
                    if method=='delta' and a is not None:
                        tensors[f'{i}/{name}.indices']=a.linear_indices.cpu().clone()
                        assert not torch.count_nonzero(a.values)
            torch.save(tensors,Path(folder)/'initialization.pt')
        return dict(task_index=k,task_subseed=seed,training_seed=self.args.seed,
            lr=self.args.lr,parameters=count,signature=signature,resampling=resampling,
            optimizer=optimizer,base_check=base_check,original_base=self._original_base)

    @torch.no_grad()
    def save_canonical_delta(self,folder):
        if self.args.lora_rank or torch.distributed.get_rank()!=0:return
        from slime.backends.megatron_utils.delta_rl import projection_specs
        result={}
        for chunk in self.model:
            for name,module in chunk.named_modules():
                a=getattr(module,'delta_rl',None)
                if a is None:continue
                flat=a.linear_indices.long();selected_rows=flat//a.n_in
                consumed=0
                for target,rows,hf_name in projection_specs(self.args,name):
                    reverse=torch.full((a.n_out,),-1,device=flat.device,dtype=torch.long)
                    reverse[rows.to(flat.device)]=torch.arange(len(rows),device=flat.device)
                    mapped=reverse[selected_rows];mask=mapped>=0
                    indices=mapped[mask]*a.n_in+flat[mask]%a.n_in
                    order=indices.argsort();indices=indices[order]
                    values=a.values.detach()[mask][order].float()
                    base=a.base_values[mask][order]
                    assert torch.all(indices[1:]>indices[:-1])
                    result[hf_name+'.weight']=dict(indices=indices.cpu(),values=values.cpu(),base_values=base.cpu(),shape=(len(rows),a.n_in))
                    consumed+=indices.numel()
                assert consumed==flat.numel()
        assert sum(s['indices'].numel() for s in result.values())==int(os.environ['TRACE_EXPECTED_PARAMS'])
        torch.save(result,Path(folder)/'canonical_delta.pt')
