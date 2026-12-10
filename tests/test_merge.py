from copy import deepcopy
import pytest
import torch

from glimmer_slider.merge import merge
from glimmer_slider.storage import load_adapter
from test_pipeline import IDENTITY
from test_sampling_speed import raw_banks

pytestmark = pytest.mark.historical  # every test builds glimmer_slider.host sliders


@pytest.mark.parametrize("model_id", ["meta-glimmer", "meta-glimmer-30b"])
def test_one_file_replays_independent_particle_and_ordinary_contributions(
    raw_banks, tmp_path, model_id
):
    original, eager, _, rack, _ = raw_banks
    sources = rack.artifacts
    weights = [1.5, -0.75, 0.25]
    out = tmp_path / "combined.safetensors"
    merge(
        {
            "model": model_id,
            "sources": [
                {"path": s.path, "weight": w, "sha256": s.sha256}
                for s, w in zip(sources, weights)
            ],
            "output": str(out),
            "options": {},
        }
    )
    # Reuse the first merged artifact from either CLI name with a third adapter.
    from particle_slider_merging.task import file_hash

    second_path = tmp_path / "with-third.safetensors"
    other = "meta-glimmer" if model_id == "meta-glimmer-30b" else "meta-glimmer-30b"
    merge(
        {
            "model": other,
            "sources": [
                {"path": str(out), "sha256": file_hash(out), "weight": 1.0},
                {"path": sources[2].path, "sha256": sources[2].sha256, "weight": 0.25},
            ],
            "output": str(second_path),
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
        assert record["model"] == "meta-glimmer"
        assert len(record["leaves"]) == 3
    finally:
        blend.detach()

    nested, record = load_adapter(model, IDENTITY, second_path)
    try:
        with (
            rack.using({s.id: w for s, w in zip(sources, [1.5, -0.75, 0.5])}),
            nested.scaled(1.0),
        ):
            torch.testing.assert_close(eager(ids).logits, model(ids).logits)
        assert len(record["leaves"]) == 4
    finally:
        nested.detach()
