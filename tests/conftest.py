import importlib.metadata
import json
import os
from pathlib import Path

import pytest
import torch

from glimmer_slider.upstream import load_upstream

LEGACY_COMMIT = "82b72661c03377f348ccb76de37cd4ca02d45a8d"
LEGACY_REASON = ("needs the historical PG82 stack: ParticleGAN 82b72661 (the [legacy] extra, "
                 "which is not published) and the pinned particle-sliders checkout")


def _legacy_particlegan_installed():
    try:
        dependency = importlib.metadata.distribution("particlegan")
    except importlib.metadata.PackageNotFoundError:
        return False
    origin = json.loads(dependency.read_text("direct_url.json") or "{}")
    return origin.get("vcs_info", {}).get("commit_id") == LEGACY_COMMIT


LEGACY = _legacy_particlegan_installed()


def _mem_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    return 0


def pytest_addoption(parser):
    parser.addoption("--upstream", default=os.environ.get("PARTICLE_SLIDERS_ROOT"))


def pytest_configure(config):
    config.addinivalue_line("markers", "historical: runs the pinned upstream PG82 game through glimmer_slider.host")


@pytest.fixture(scope="session")
def original_api(request):
    if not LEGACY:
        pytest.skip(LEGACY_REASON)
    root = request.config.getoption("--upstream")
    if root is None:
        raise pytest.UsageError("Supply --upstream=/path/to/pinned/particle-sliders")
    torch.set_num_threads(1)
    return load_upstream(root)


@pytest.fixture(autouse=True)
def _historical_upstream(request):
    # With the legacy stack installed every test loads the pinned upstream, as before.
    if LEGACY:
        request.getfixturevalue("original_api")
    elif request.node.get_closest_marker("historical"):
        pytest.skip(LEGACY_REASON)


@pytest.fixture
def host_ram_reserve():
    if _mem_available() < 16 * 1024**3 + 64:
        pytest.skip("load_local's default 16 GiB free-RAM reserve needs the large-memory host")
