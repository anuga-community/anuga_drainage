"""Coupler(subcycle=True): the exchange re-evaluated at every pipedream sub-step.

An empty pipe between two pits under 3 m of water. Held for a whole 1 s
exchange, the orifice flow keeps pouring in after the pits are full: their heads
shoot to 36-39 m and the run ends with them at 10.7 and 15.1 m, not at the 13 m
water surface they must settle to. Re-evaluated at each sub-step, the flow stops
as a pit head reaches the surface: 13.02 m at most, 12.98 m at the end.
"""
import numpy as np
import pytest

anuga = pytest.importorskip("anuga")
pytest.importorskip("pipedream_solver")
from anuga_drainage import couple_from_inp  # noqa: E402

INP = """[OPTIONS]
FLOW_UNITS CMS

[JUNCTIONS]
;name invert maxdepth initdepth surdepth aponded
J1 8.0 2.0 0 0 0
J2 7.9 2.0 0 0 0

[CONDUITS]
;name from to length roughness inoffset outoffset initflow maxflow
C1 J1 J2 40 0.013 0 0 0 0

[XSECTIONS]
;link shape geom1 geom2 geom3 geom4 barrels
C1 CIRCULAR 0.375 0 0 0 1

[COORDINATES]
J1 10 10
J2 50 10
"""
SURFACE = 13.0   # a 3 m pond over everything, bed at 10 m


def _run(tmp_path, subcycle, time_average, flap_gates=None):
    inp = tmp_path / "net.inp"
    inp.write_text(INP)
    dom = anuga.rectangular_cross_domain(30, 10, len1=60.0, len2=20.0)
    dom.set_quantity("elevation", 10.0)
    dom.set_quantity("friction", 0.03)
    dom.set_quantity("stage", SURFACE)
    dom.set_boundary({t: anuga.Reflective_boundary(dom) for t in dom.get_boundary_tags()})
    cp = couple_from_inp(dom, str(inp), backend="pipedream", manhole_area=0.81,
                         n_sides=4, internal_links=4, pipedream_max_step=0.01,
                         pit_area=1e-4, time_average=time_average, subcycle=subcycle,
                         flap_gates=flap_gates)
    # A full pipe's head comes from its Preissmann slot; pipedream's default (0.001 of
    # the width) is so narrow that a filling pipe rings to 16-31 m even with the
    # exchange sub-cycled. 0.01, anuga_drainage's own value for force mains, is what
    # makes the head settle (measured: 13.02 m peak, 12.98 m at the end).
    cp.handle._g2_ik = np.maximum(np.asarray(cp.handle._g2_ik, dtype=float), 0.01)
    top, taken = -np.inf, 0.0
    for t in dom.evolve(yieldstep=1.0, finaltime=30.0):
        q = cp.coupler.step(1.0).Q_in
        taken += float(q.sum())
        top = max(top, float(np.max(cp.backend.get_heads())))
    return top, taken, cp


def test_held_exchange_overshoots(tmp_path):
    top, _, cp = _run(tmp_path, subcycle=False, time_average=0.0)
    assert top > SURFACE + 1.0       # the premise: far above any water in the model
    assert not np.allclose(cp.backend.get_heads(), SURFACE, atol=0.05)   # and does not settle


def test_subcycled_exchange_stops_at_the_surface(tmp_path):
    top, taken, cp = _run(tmp_path, subcycle=True, time_average=0.0)
    assert cp.coupler.subcycle is True
    assert taken > 0.5                # water still went into the network
    assert top < SURFACE + 0.1        # and no pit rose above the water over it
    assert np.allclose(cp.backend.get_heads(), SURFACE, atol=0.05)   # settled at the surface


def test_subcycled_volume_accounting(tmp_path):
    # what the surface gave up is what the backend counts as injected
    _, taken, cp = _run(tmp_path, subcycle=True, time_average=0.0)
    assert np.isclose(cp.backend.coupling_inflow_volume(), taken * 1.0)


def test_flap_gate_holds_when_subcycled(tmp_path):
    # J2 is gated under a 3 m pond: nothing may enter there, at any sub-step,
    # while J1 still fills the pipe.
    _, taken, cp = _run(tmp_path, subcycle=True, time_average=0.0, flap_gates=["J2"])
    at_J1, at_J2 = cp.backend.coupling_inflow_volumes()
    assert at_J1 > 0.5
    assert at_J2 <= 0.0


def test_default_is_unchanged(tmp_path):
    (tmp_path / "net.inp").write_text(INP)
    inp = tmp_path / "net.inp"
    dom = anuga.rectangular_cross_domain(6, 2, len1=60.0, len2=20.0)
    cp = couple_from_inp(dom, str(inp), backend="pipedream")
    assert cp.coupler.subcycle is False
