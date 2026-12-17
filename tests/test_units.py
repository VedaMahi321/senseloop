"""Fast unit checks that need no PHY run (the NVIDIA SDK is not imported)."""
import numpy as np
import pytest
from senseloop import airan, metrics
from senseloop.scene import parking_lot, Target


def test_ula_gain_peak_is_array_gain():
    assert airan.ula_gain_db(32, 10.0, 10.0) == pytest.approx(10 * np.log10(32), abs=1e-6)
    assert airan.ula_gain_db(32, 10.0, 30.0) < airan.ula_gain_db(32, 10.0, 10.0) - 10


def _straight(v=(-4.0, -2.0)):
    return Target("car", "car", np.array([12.0, 34.0, 0.8]), np.array([*v, 0.0]), 10.0)


def test_beam_management_perfect_track_matches_fast_sweep_with_fewer_probes():
    sc, car = parking_lot(), _straight()
    dt = 0.128
    states = [(t, np.r_[car.pos(t)[:2], car.v[:2]]) for t in np.arange(0, 6, dt)]
    out = airan.beam_management(sc, car, states, dt)
    sa, sw = out["sensing_aided"], out["sweep_20ms"]
    assert sa["probes_per_s"] == pytest.approx(150, rel=0.02)
    assert sw["probes_per_s"] == pytest.approx(1600, rel=0.02)
    assert sa["snr_loss_db_mean"] <= sw["snr_loss_db_mean"] + 1e-9
    assert out["sweep_160ms"]["snr_loss_db_mean"] > sa["snr_loss_db_mean"]


def test_blockage_perfect_forecast_has_no_outage_and_is_never_worse():
    sc, car = parking_lot(), _straight()
    dt = 0.128
    states = [(t, np.r_[car.pos(t)[:2], car.v[:2]]) for t in np.arange(0, 6, dt)]
    out = airan.blockage(sc, (-20, 25, 2.5), (20, 25, 1.5), car, states, dt)
    assert out["blockage_events"] == 1
    assert out["predictive_outage_s"] == 0.0
    assert out["reactive_outage_s"] == pytest.approx(0.06, abs=0.006)


def test_blockage_wrong_forecast_falls_back_to_reactive():
    sc, car = parking_lot(), _straight()
    dt = 0.128
    far = [(t, np.r_[car.pos(t)[:2] + [0, 30], car.v[:2]]) for t in np.arange(0, 6, dt)]
    out = airan.blockage(sc, (-20, 25, 2.5), (20, 25, 1.5), car, far, dt)
    assert out["predictive_outage_s"] == pytest.approx(out["reactive_outage_s"], abs=1e-9)
    assert out["predictive_time_on_second_trp_while_clear_s"] == 0.0


def test_gospa_basic():
    truth = np.array([[0.0, 0.0], [10.0, 0.0]])
    assert metrics.gospa(truth.copy(), truth)[0] == pytest.approx(0.0, abs=1e-12)
    g_miss = metrics.gospa(truth[:1], truth)
    assert g_miss[2] == 1
