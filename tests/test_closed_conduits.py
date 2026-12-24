"""Closed conduits in pipedream: the slot and pit_area defaults.

pipedream adds ``A_s`` (``pit_area``) as water surface at EVERY internal point
of every conduit, full or not, and gives a CIRCULAR / RECT_CLOSED conduit a
Preissmann slot of 0.001 of its width when told 0. With pit_area 1 m2 and that
slot, three things went wrong, each reproduced here with water poured into one
junction of a network with no outlet:

1. a DROWNED pipe stored several times its real volume (1 m2 per internal
   point), so its level rose a fifth as fast as it should;
2. an EMPTY 375 mm pipe fed at its low end blew up (past 2,000 m in 60 s);
3. a network fed at a dead end, water climbing a steep pipe that ran full at
   one end and dry at the other, blew up whatever pit_area was.

With pit_area 1e-4 m2 and a 0.01 slot (as for force mains) all three behave:
the drowned level follows the real storage (junctions plus slot), the empty
pipe fills smoothly, and the network holds what was poured in.
"""
import numpy as np
import pytest

from anuga_drainage.inp import read_inp, inp_to_pipedream

D, PIT, STEP = 0.375, 0.81, 0.01


def _hyd():
    hyd = pytest.importorskip("pipedream_solver.hydraulics")
    if hyd.SuperLink.__module__ != "pipedream_solver.nsuperlink":
        pytest.skip("needs pipedream's numba solver")
    return hyd


def _inp(tmp_path, junctions, conduits):
    t = "[OPTIONS]\nFLOW_UNITS CMS\n[JUNCTIONS]\n"
    t += "".join(f"{n} {z} 0 0 0 0\n" for n, z, _ in junctions)
    t += "[CONDUITS]\n" + "".join(f"{n} {a} {b} {L} 0.013 0 0 0 0\n" for n, a, b, L in conduits)
    t += "[XSECTIONS]\n" + "".join(f"{n} CIRCULAR {D} 0 0 0 1\n" for n, *_ in conduits)
    t += "[COORDINATES]\n" + "".join(f"{n} {x} 0\n" for n, _, x in junctions)
    p = tmp_path / "net.inp"
    p.write_text(t)
    return str(p)


def _pour(hyd, sj, sl, into, Q, T):
    link = hyd.SuperLink(sl, sj, internal_links=6)
    q = np.zeros(len(sj))
    q[list(sj["name"]).index(into)] = Q
    for _ in range(int(round(T / STEP))):
        link.step(Q_in=q, dt=STEP)
    H = np.asarray(link.H_j, dtype=float)
    assert np.all(np.isfinite(H))
    return link, H


def test_defaults_are_a_slot_and_a_tiny_pit_area(tmp_path):
    sj, sl = inp_to_pipedream(read_inp(_inp(tmp_path, [("U", 0, 0), ("D", 0, 10)], [("C1", "U", "D", 10)])))
    assert (sl["g2"] == 0.01).all() and (sl["A_s"] == 1e-4).all()


@pytest.mark.parametrize("slope", [0.0, -0.02])         # flat, and rising against the flow
def test_drowned_pipe_stores_only_its_real_volume(tmp_path, slope):
    hyd = _hyd()
    L = 18.5
    z0 = slope * L
    H0 = max(z0, 0.0) + D + 1.0                          # 1 m over the crown
    sj, sl = inp_to_pipedream(read_inp(_inp(tmp_path, [("U", z0, 0), ("D", 0.0, L)], [("C1", "U", "D", L)])), manhole_area=PIT)
    sj["h_0"] = H0 - sj["z_inv"]
    sl["h_0"] = H0 - z0 / 2
    _, H = _pour(hyd, sj, sl, "D", 0.02, 120.0)
    surface = 2 * PIT + 0.01 * D * L                     # the two junctions, and the slot
    rise = 0.02 * 120.0 / surface
    assert H.mean() - H0 == pytest.approx(rise, rel=0.015)


@pytest.mark.parametrize("slope", [0.0, 0.004])        # flat, and fed at its low end
def test_empty_pipe_fills_without_blowing_up(tmp_path, slope):
    hyd = _hyd()
    L = 18.5
    sj, sl = inp_to_pipedream(read_inp(_inp(tmp_path, [("U", slope * L, 0), ("D", 0.0, L)], [("C1", "U", "D", L)])))
    _, H = _pour(hyd, sj, sl, "D", 0.02, 60.0)
    assert H.max() <= slope * L + 0.02 * 60.0 / (2 * PIT) + D


@pytest.mark.parametrize("Q", [0.1, 0.3, 1.0])
def test_network_filled_from_a_dead_end_holds_what_was_poured_in(tmp_path, Q):
    # A real road network: 6 junctions, 5 pipes, a dead end at J5, no outlet.
    # Water poured into J5 climbs the steep (2.6%) C3 while its top end is dry.
    hyd = _hyd()
    J = [("J1", 22.83, 0.0), ("J2", 21.45, 22.6), ("J3", 20.37, 47.3), ("J4", 19.86, 67.2), ("J5", 19.79, 85.7), ("J6", 21.88, 12.0)]
    C = [("C1", "J1", "J2", 22.634), ("C2", "J2", "J3", 24.669), ("C3", "J3", "J4", 19.888), ("C4", "J4", "J5", 18.484), ("C5", "J6", "J2", 10.535)]
    sj, sl = inp_to_pipedream(read_inp(_inp(tmp_path, J, C)), manhole_area=PIT)
    link, H = _pour(hyd, sj, sl, "J5", Q, 60.0)
    held = float(np.sum(np.asarray(link._A_sj) * (H - np.asarray(sj["z_inv"])))
                 + np.sum(np.asarray(link.A_ik) * np.asarray(link._dx_ik)))
    assert held == pytest.approx(Q * 60.0, rel=0.10)      # link-average areas: a rough sum
