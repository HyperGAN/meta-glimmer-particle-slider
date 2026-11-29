from copy import deepcopy
import torch

from glimmer_slider.merge import merge
from glimmer_slider.storage import load_adapter
from test_pipeline import IDENTITY
from test_sampling_speed import raw_banks


def test_one_file_replays_independent_particle_and_ordinary_contributions(
    raw_banks, tmp_path
):
    original, eager, _, rack, _ = raw_banks
    sources = rack.artifacts
    weights = [1.5, -0.75, 0.25]
    out = tmp_path / "combined.safetensors"
    merge(
        {
            "model": "meta-glimmer",
            "sources": [
                {"path": s.path, "weight": w, "sha256": s.sha256}
                for s, w in zip(sources, weights)
            ],
            "output": str(out),
            "options": {},
        }
    )
    model = deepcopy(original)
    blend, record = load_adapter(model, IDENTITY, out)
    try:
        ids = torch.tensor([[3, 4, 5]])
        for alpha in (0.0, 0.5, 1.0, -1.0):
            with (
                rack.using({s.id: w * alpha for s, w in zip(sources, weights)}),
                blend.scaled(alpha),
            ):
                assert torch.equal(eager(ids).logits, model(ids).logits)
        assert len(record["leaves"]) == 3
    finally:
        blend.detach()
