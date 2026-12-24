import os, numpy as np, pytest
anuga = pytest.importorskip("anuga")
pytest.importorskip("pipedream_solver")
from anuga_drainage import couple_from_inp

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
C1 CIRCULAR 0.5 0 0 0 1

[COORDINATES]
J1 10 10
J2 50 10
"""

def _run(tmp_path, gates):
    inp = tmp_path / "net.inp"; inp.write_text(INP)
    dom = anuga.rectangular_cross_domain(30, 10, len1=60.0, len2=20.0)
    dom.set_quantity("elevation", 10.0)
    dom.set_quantity("friction", 0.03)
    # a 1 m pond over the downstream pit only (x > 40), the rest dry
    dom.set_quantity("stage", lambda x, y: np.where(x > 40.0, 11.0, 10.0))
    dom.set_boundary({t: anuga.Reflective_boundary(dom) for t in dom.get_boundary_tags()})
    cp = couple_from_inp(dom, str(inp), backend="pipedream", manhole_area=1.0,
                         n_sides=4, internal_links=4, pipedream_max_step=0.01,
                         flap_gates=gates)
    into_j2 = 0.0                            # water taken in from the surface at J2
    for t in dom.evolve(yieldstep=1.0, finaltime=30.0):
        q = cp.coupler.step(1.0).Q_in
        into_j2 += max(q[1], 0.0) * 1.0
    return into_j2, cp.coupler

def test_gated_outfall_takes_no_water(tmp_path):
    in_open, _ = _run(tmp_path, gates=None)
    in_gate, c_gate = _run(tmp_path, gates=["J2"])
    assert in_open > 0.5                     # ungated: the pond drains into the pipe at J2
    assert c_gate.outflow_only.tolist() == [False, True]
    assert in_gate == 0.0                    # gated: nothing enters at J2

def test_unknown_name_refused(tmp_path):
    inp = tmp_path / "net.inp"; inp.write_text(INP)
    dom = anuga.rectangular_cross_domain(6, 2, len1=60.0, len2=20.0)
    with pytest.raises(ValueError, match="flap_gates names not in"):
        couple_from_inp(dom, str(inp), backend="pipedream", flap_gates=["J9"])
