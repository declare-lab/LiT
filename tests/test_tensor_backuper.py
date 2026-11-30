import pytest
import torch

from slime.utils.tensor_backper import TensorBackuper


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned CUDA snapshot")
def test_immutable_snapshot_reuse_keeps_current_delta_and_independent_tags():
    tensors = {
        "base.weight": torch.ones(64, device="cuda"),
        "layer.delta_rl.values": torch.zeros(8, device="cuda"),
        "layer.delta_rl.linear_indices": torch.arange(8, device="cuda", dtype=torch.int32),
    }
    snapshots = TensorBackuper(lambda: tensors.items())

    def skip(name):
        return not name.endswith(".delta_rl.values")

    snapshots.backup("actor", skip_existing=skip)
    base = snapshots.get("actor")["base.weight"]
    version = base._version
    tensors["layer.delta_rl.values"].add_(0.5)
    snapshots.backup("actor", skip_existing=skip)
    assert base._version == version, "Frozen base was unnecessarily copied"
    torch.testing.assert_close(snapshots.get("actor")["layer.delta_rl.values"], torch.full((8,), 0.5))
    snapshots.backup("other", skip_existing=skip)
    assert snapshots.get("other")["base.weight"].data_ptr() != base.data_ptr()
    # Default behavior continues updating every weight (full training / LoRA).
    tensors["base.weight"].add_(2)
    snapshots.backup("actor")
    torch.testing.assert_close(base, torch.full((64,), 3.0))
    snapshots.restore("other")
    torch.testing.assert_close(tensors["base.weight"].cpu(), torch.ones(64))
