"""One strength-controlled artifact for independently routed PG82 Glimmer sliders."""

import json
from types import SimpleNamespace

from safetensors import safe_open

from .host import TARGET
from .storage import STUDENT, TEACHER
from .upstream import REVISION


MODEL = "meta-glimmer"
STUDIO_MODEL = "meta-glimmer-30b"
UNION = "particle-slider-native-union-v1"


def _cohort(path, model):
    if model != MODEL:
        raise ValueError("Expected the Meta Glimmer PG82 interface")
    with safe_open(path, framework="pt", device="cpu") as stream:
        record = json.loads((stream.metadata() or {}).get("glimmer_slider", "{}"))
        if (
            record.get("format") not in (TEACHER, STUDENT)
            or record.get("upstream_revision") != REVISION
            or record.get("rank") != 8
            or record.get("alpha") != 8
            or (record.get("training") or {}).get("weights") != "raw"
        ):
            raise ValueError(
                "Expected an original raw PG82 particle or distilled Glimmer adapter"
            )
        base = record["base"]
        projections = base["projections"]
        if not projections or not all(TARGET.fullmatch(name) for name in projections):
            raise ValueError("Invalid Glimmer text projection set")
        particle = record["format"] == TEACHER
        shapes = {"particles": [128, 4]} if particle else {}
        # JSON native metadata sorts target names. The tensor indices use model
        # traversal order, with q, k, v and output projections in each layer.
        order = {"q_proj": 0, "k_proj": 1, "v_proj": 2, "o_proj": 3}

        def position(name):
            layer, part = TARGET.fullmatch(name).groups()
            return int(layer), order[part]

        for i, name in enumerate(sorted(projections, key=position)):
            inputs, outputs = projections[name]
            prefix = f"branches.{i}."
            shapes.update(
                {
                    prefix + "alpha": [],
                    prefix + "lora_down.weight": [8, inputs],
                    prefix + "lora_up.weight": [outputs, 8],
                }
            )
            if particle:
                for label, widths in (
                    ("net", (12, 48, 48, 48, 8)),
                    ("router", (8, 16, 16, 16, 4)),
                ):
                    for j, (a, b) in enumerate(zip(widths, widths[1:])):
                        key = prefix + f"bridge.{label}.{2 * j}."
                        shapes.update({key + "weight": [b, a], key + "bias": [b]})
        if set(stream.keys()) != set(shapes):
            raise ValueError("Glimmer checkpoint has unexpected branch weights")
        for key, shape in shapes.items():
            array = stream.get_tensor(key)
            if (
                list(array.shape) != shape
                or not array.isfinite().all()
                or (key.endswith(".alpha") and float(array) != 8)
                or (not key.endswith(".alpha") and str(array.dtype) != "torch.float32")
            ):
                raise ValueError(f"Invalid native Glimmer tensor {key}")
    return {"base": base, "upstream_revision": REVISION}


def merge(request):
    from particle_slider_merging.union import write_union

    if request["model"] not in (MODEL, STUDIO_MODEL):
        raise ValueError("Expected the Meta Glimmer PG82 model")
    # Keep a stable native model ID in the file so both CLI names can reopen
    # and recursively combine artifacts created before or after the Studio alias.
    return write_union({**request, "model": MODEL}, validate=_cohort)


def read_components(bank, path):
    from particle_slider_merging.union import open_union, read_manifest
    from safetensors.torch import load_file
    from .sampler import _Adapter

    cohort = read_manifest(path, model=MODEL)["cohort"]
    if cohort != {"base": bank.spec, "upstream_revision": REVISION}:
        raise ValueError("Merged adapter belongs to a different Glimmer base")
    with open_union(path, model=MODEL) as members:
        parts = []
        for leaf, weight in members:
            if _cohort(leaf, MODEL) != cohort:
                raise ValueError("Glimmer union source differs from the declared base")
            with safe_open(leaf, framework="pt", device="cpu") as sf:
                record = json.loads(sf.metadata()["glimmer_slider"])
            parts.append(
                (
                    _Adapter(
                        bank.targets,
                        load_file(leaf),
                        particle=record["format"] == TEACHER,
                        device=bank.device,
                    ),
                    weight,
                )
            )
    return SimpleNamespace(components=tuple(parts))


class SingleUnion:
    def __init__(self, model, identity, path, *, execution):
        from .sampler import ResidentSliders, describe

        member = describe(
            path, id="merge", title="Merged slider", qualification="signed native union"
        )
        self.bank = ResidentSliders(model, identity, [member], execution=execution)

    def scaled(self, strength):
        return self.bank.using({"merge": strength})

    def detach(self):
        self.bank.detach()
