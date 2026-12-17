"""The torch backend must reproduce the NumPy path (needs torch and the Aerial ISAC SDK)."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("senseloop.sense")           # puts the SDK on the path (AERIAL_ISAC_SRC)
pytest.importorskip("aerial_isac.sensing.torch_ops")

from senseloop.scene import parking_lot          # noqa: E402
from senseloop import phy, sense, gpu             # noqa: E402

DEV = gpu.device("auto")


@pytest.fixture(scope="module")
def frame():
    sc = parking_lot(0)
    L = len(sc.ues)
    r1 = np.random.default_rng(5)
    Hn = [phy.srs_csi(sc, l, 0.3, 128, r1)[0] for l in range(L)]
    Ht = gpu.srs_csi_links(sc, 0.3, 128, np.random.default_rng(5), DEV)
    return sc, Hn, Ht


def test_srs_simulation_matches(frame):
    sc, Hn, Ht = frame
    for l, h in enumerate(Hn):
        assert np.abs(Ht[l].cpu().numpy() - h).max() <= 1e-5 * np.abs(h).max()


def test_range_doppler_matches(frame):
    sc, Hn, Ht = frame
    maps = [sense.rd_map(sc, sense.stitch_clock(h)) for h in Hn]
    rd, ex, ra = gpu.rd_maps(sc, gpu.stitch_clock(Ht))
    for l, (m, e, r) in enumerate(maps):
        assert np.abs(rd[l].cpu().numpy() - m).max() <= 1e-4 * m.max()
    assert np.allclose(ex, maps[0][1]) and np.allclose(ra, maps[0][2])


def test_position_search_matches(frame):
    sc, Hn, _ = frame
    maps = [sense.rd_map(sc, sense.stitch_clock(h)) for h in Hn]
    a = sense.localise_rdv(sc, maps)
    b = gpu.localise_rdv(sc, torch.as_tensor(np.stack([m[0] for m in maps]), device=DEV), maps[0][1], maps[0][2])
    assert len(a) == len(b)
    for x, y in zip(a, b):
        assert np.allclose(x["pos"], y["pos"]) and np.allclose(x["vel"], y["vel"])
        assert x["score_db"] == pytest.approx(y["score_db"], abs=1e-3)
