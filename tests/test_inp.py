"""Tests for the SWMM .inp parser and pipedream converter (no ANUGA/pyswmm)."""
import numpy as np
import pytest

from anuga_drainage.inp import (
    read_inp, inp_to_pipedream, InpNetwork, _shape_geometry,
)

_INP = """\
[TITLE]
Test network

[JUNCTIONS]
;;Name   Elev   MaxD   InitD   Sur   Apond
J1       10.0   2.0    0.5     0     0
J2        9.0   2.0    0       0     0

[OUTFALLS]
;;Name   Elev   Type   Stage   Gated
O1        8.0   FREE           NO

[CONDUITS]
;;Name   From   To    Len    Rough   InOff   OutOff   InitFlow   MaxFlow
C1       J1     J2    20.0   0.013   0       0        0          0
C2       J2     O1    10.0   0.013   0       0        0          0

[XSECTIONS]
;;Link   Shape       Geom1   Geom2   Geom3   Geom4   Barrels
C1       CIRCULAR    0.5     0       0       0       1
C2       RECT_OPEN   1.0     2.0     0       0       1

[COORDINATES]
;;Node   X      Y
J1       0.0    0.0
J2       20.0   0.0
O1       30.0   5.0
"""


@pytest.fixture
def inp_path(tmp_path):
    p = tmp_path / "net.inp"
    p.write_text(_INP)
    return str(p)


def test_read_inp_sections(inp_path):
    inp = read_inp(inp_path)
    assert list(inp.junctions["name"]) == ["J1", "J2"]
    assert list(inp.outfalls["name"]) == ["O1"]
    assert list(inp.conduits["name"]) == ["C1", "C2"]
    assert list(inp.xsections["link"]) == ["C1", "C2"]
    assert len(inp.coordinates) == 3
    # numeric coercion
    assert inp.junctions.loc[0, "elevation"] == 10.0
    assert inp.conduits.loc[0, "length"] == 20.0


def test_inp_to_pipedream_superjunctions(inp_path):
    sj, sl = inp_to_pipedream(read_inp(inp_path), manhole_area=1.5, h_0=1e-4)
    assert list(sj["name"]) == ["J1", "J2", "O1"]          # junctions then outfalls
    assert list(sj["id"]) == [0, 1, 2]
    assert list(sj["z_inv"]) == [10.0, 9.0, 8.0]
    assert list(sj["bc"]) == [False, False, True]          # outfall is a boundary
    assert (sj["c"] == 1.5).all()                          # manhole_area -> storage c
    assert sj.loc[0, "h_0"] == 0.5                         # junction init depth honoured
    assert sj.loc[1, "h_0"] == pytest.approx(1e-4)         # default where none given
    assert list(sj.loc[2, ["map_x", "map_y"]]) == [30.0, 5.0]


def test_inp_to_pipedream_superlinks(inp_path):
    sj, sl = inp_to_pipedream(read_inp(inp_path), pit_area=1.2)
    assert list(sl["name"]) == ["C1", "C2"]
    assert list(sl["sj_0"]) == [0, 1]                      # J1->J2, J2->O1 by id
    assert list(sl["sj_1"]) == [1, 2]
    assert list(sl["dx"]) == [20.0, 10.0]
    assert list(sl["shape"]) == ["circular", "rect_open"]
    assert sl.loc[0, "g1"] == 0.5                          # circular diameter
    assert list(sl.loc[1, ["g1", "g2"]]) == [1.0, 2.0]     # rect height, width
    assert (sl["A_s"] == 1.2).all()                        # pit_area


def test_shape_geometry_conversions():
    # direct (height/width) shapes
    assert _shape_geometry("CIRCULAR", 0.5, 0, 0, 0) == (0.5, 0.01, 0.0, 0.0)          # Preissmann slot
    assert _shape_geometry("RECT_CLOSED", 1.0, 2.0, 0, 0) == (1.0, 2.0, 0.01, 0.0)      # slot in g3
    assert _shape_geometry("RECT_OPEN", 1.0, 2.0, 0, 0) == (1.0, 2.0, 0.0, 0.0)
    assert _shape_geometry("HORIZ_ELLIPSE", 1.2, 1.8, 0, 0) == (1.2, 1.8, 0.0, 0.0)
    # triangular: SWMM top width 4 at height 2 -> pipedream slope m = 4/(2*2) = 1
    assert _shape_geometry("TRIANGULAR", 2.0, 4.0, 0, 0) == (2.0, 1.0, 0.0, 0.0)
    # trapezoidal: two SWMM bank slopes -> single mean slope
    assert _shape_geometry("TRAPEZOIDAL", 2.0, 3.0, 1.0, 3.0) == (2.0, 3.0, 2.0, 0.0)
    # force_main: diameter kept; SWMM Geom2 (roughness) is dropped for the slot default
    g1, g2, g3, g4 = _shape_geometry("FORCE_MAIN", 0.6, 130.0, 0, 0)
    assert (g1, g3, g4) == (0.6, 0.0, 0.0) and g2 == pytest.approx(0.01)


def test_triangular_area_round_trips_through_pipedream():
    # SWMM triangle height=2, top width=4 -> full area = 0.5*4*2 = 4 m^2.
    g = pytest.importorskip("pipedream_solver.geometry")
    import numpy as np
    g1, m, _, _ = _shape_geometry("TRIANGULAR", 2.0, 4.0, 0, 0)
    A = g.Triangular().A_ik(np.array([2.0]), np.array([2.0]),
                            np.array([g1]), np.array([m]))
    assert float(A[0]) == pytest.approx(4.0)


def test_irregular_shape_not_yet_supported(inp_path):
    inp = read_inp(inp_path)
    inp.xsections.loc[0, "shape"] = "IRREGULAR"
    with pytest.raises(NotImplementedError, match="TRANSECTS"):
        inp_to_pipedream(inp)


def test_unsupported_shape_raises(inp_path):
    inp = read_inp(inp_path)
    inp.xsections.loc[0, "shape"] = "EGG"                  # no pipedream equivalent
    with pytest.raises(ValueError, match="no pipedream equivalent"):
        inp_to_pipedream(inp)


def test_conduit_without_xsection_raises(inp_path):
    inp = read_inp(inp_path)
    inp.xsections = inp.xsections.iloc[0:0]                # drop all xsections
    with pytest.raises(ValueError, match="no \\[XSECTIONS\\] entry"):
        inp_to_pipedream(inp)


# --- [OPTIONS]: link offsets, units; per-junction storage; barrels -----------

def _with(text, old, new):
    assert old in text
    return text.replace(old, new)


def _write(tmp_path, text, name="opt.inp"):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_options_parsed(tmp_path):
    p = _write(tmp_path, "[OPTIONS]\nFLOW_UNITS  cms\nLINK_OFFSETS  elevation\n" + _INP)
    inp = read_inp(p)
    assert inp.flow_units == "CMS"
    assert inp.link_offsets == "ELEVATION"
    assert read_inp(_write(tmp_path, _INP, "plain.inp")).link_offsets == "DEPTH"   # SWMM default


def test_elevation_offsets_become_heights_above_invert(tmp_path):
    # J1 invert 10, J2 invert 9, O1 invert 8. As ELEVATION offsets: C1 leaves J1 at
    # 10.2 and enters J2 at 9.1; C2 leaves J2 at its invert ('*') and enters O1 at
    # 7.5, below O1's invert, so at the invert.
    text = _with(_INP, "C1       J1     J2    20.0   0.013   0       0 ",
                       "C1       J1     J2    20.0   0.013   10.2    9.1 ")
    text = _with(text, "C2       J2     O1    10.0   0.013   0       0 ",
                       "C2       J2     O1    10.0   0.013   *       7.5 ")
    _, sl = inp_to_pipedream(read_inp(_write(tmp_path, "[OPTIONS]\nLINK_OFFSETS ELEVATION\n" + text)))
    np.testing.assert_allclose(sl["in_offset"], [0.2, 0.0])
    np.testing.assert_allclose(sl["out_offset"], [0.1, 0.0])


def test_elevation_offset_of_zero_is_a_real_level(tmp_path):
    # with inverts below 0 m, an ELEVATION offset of 0.0 is ABOVE the invert
    text = _INP.replace("J1       10.0", "J1       -3.0").replace("J2        9.0", "J2       -4.0")
    text = text.replace("O1        8.0", "O1       -5.0")
    _, sl = inp_to_pipedream(read_inp(_write(tmp_path, "[OPTIONS]\nLINK_OFFSETS ELEVATION\n" + text)))
    np.testing.assert_allclose(sl["in_offset"], [3.0, 4.0])
    np.testing.assert_allclose(sl["out_offset"], [4.0, 5.0])


def test_depth_offsets_unchanged(tmp_path):
    text = _with(_INP, "C1       J1     J2    20.0   0.013   0       0 ",
                       "C1       J1     J2    20.0   0.013   0.2     0.1 ")
    _, sl = inp_to_pipedream(read_inp(_write(tmp_path, "[OPTIONS]\nLINK_OFFSETS DEPTH\n" + text)))
    np.testing.assert_allclose(sl["in_offset"], [0.2, 0.0])
    np.testing.assert_allclose(sl["out_offset"], [0.1, 0.0])


@pytest.mark.parametrize("units", ["CFS", "GPM", "MGD"])
def test_us_units_refused(tmp_path, units):
    inp = read_inp(_write(tmp_path, f"[OPTIONS]\nFLOW_UNITS {units}\n" + _INP))
    with pytest.raises(ValueError, match="feet"):
        inp_to_pipedream(inp)


@pytest.mark.parametrize("units", ["CMS", "LPS", "MLD"])
def test_si_units_accepted(tmp_path, units):
    inp_to_pipedream(read_inp(_write(tmp_path, f"[OPTIONS]\nFLOW_UNITS {units}\n" + _INP)))


def test_per_junction_storage_area(inp_path):
    sj, _ = inp_to_pipedream(read_inp(inp_path), manhole_area=[1.0, 3.0])
    np.testing.assert_allclose(sj["c"], [1.0, 3.0, 2.0])   # outfall takes the mean
    with pytest.raises(ValueError, match="2 junctions"):
        inp_to_pipedream(read_inp(inp_path), manhole_area=[1.0, 2.0, 3.0])


def _barrels(tmp_path, n):
    return _with(_INP, "C1       CIRCULAR    0.5     0       0       0       1",
                       f"C1       CIRCULAR    0.5     0       0       0       {n}")


def test_multiple_barrels_become_parallel_superlinks(tmp_path):
    text = _with(_barrels(tmp_path, 3), "C1       J1     J2    20.0   0.013   0       0        0          0",
                                        "C1       J1     J2    20.0   0.013   0       0        0.9        0")
    _, sl = inp_to_pipedream(read_inp(_write(tmp_path, text)))
    assert list(sl["name"]) == ["C1#1", "C1#2", "C1#3", "C2"]
    assert list(sl["id"]) == [0, 1, 2, 3]
    c1 = sl[sl["name"].str.startswith("C1#")]
    assert (c1["sj_0"] == 0).all() and (c1["sj_1"] == 1).all()       # all J1 -> J2
    np.testing.assert_allclose(c1["g1"], 0.5)                          # each a full 0.5 m pipe
    np.testing.assert_allclose(c1["Q_0"], 0.3)                          # InitFlow 0.9 shared out


def test_one_barrel_keeps_its_name(tmp_path):
    _, sl = inp_to_pipedream(read_inp(_write(tmp_path, _barrels(tmp_path, 1))))
    assert list(sl["name"]) == ["C1", "C2"]


@pytest.mark.parametrize("n", ["1.5", "-2"])
def test_bad_barrel_count_refused(tmp_path, n):
    with pytest.raises(ValueError, match="Barrels must be a whole number"):
        inp_to_pipedream(read_inp(_write(tmp_path, _barrels(tmp_path, n))))
