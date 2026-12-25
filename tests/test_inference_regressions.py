import pytest
import torch

from serving_llm.core import Req, SamplingParams
from serving_llm.layers import RMSNorm
from serving_llm.layers.rotary import RotaryEmbedding
from serving_llm.scheduler import CacheManager


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_low_precision_checkpoint_and_rotary(dtype):
    norm = RMSNorm(8, eps=1e-6)
    norm.load_state_dict({"weight": torch.ones(8, dtype=dtype)})
    x = torch.randn(3, 2, 8).to(dtype)
    rope = RotaryEmbedding(8, 8, 16, 10000)
    positions = torch.arange(3)
    q, k = rope.forward(positions, norm.forward(x), x)
    assert q.dtype == k.dtype == dtype
    expected = rope.forward(positions, x.float(), x.float())[1]
    torch.testing.assert_close(k, expected.to(dtype))


def test_concurrent_prefix_duplicate_uses_canonical_slots():
    table = torch.zeros((2, 4), dtype=torch.int32)
    cm = CacheManager(4, 1, table, 2)
    reqs = [
        Req(torch.tensor([1, 2]), i, 0, 2, i, SamplingParams(), None)
        for i in range(2)
    ]
    for req in reqs:
        req.cache_handle = cm.match_req(req).handle
        cm.lock(req.cache_handle)
    cm.allocate_paged(reqs)
    for req in reqs:
        req.complete_one()
        req.append_host(torch.tensor([3]))
        cm.cache_req(req, finished=False)
    # No unused slots remain. The next allocation immediately recycles both
    # duplicates, so neither active row may still point to them.
    cm.allocate_paged(reqs)
    assert table[:, :3].tolist() == [[0, 1, 2], [0, 1, 3]]
