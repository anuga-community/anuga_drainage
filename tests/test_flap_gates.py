import numpy as np, pytest
from anuga_drainage.coupler import Coupler

class _Inlet:
    def __init__(self, d, v): self.d, self.v = d, v
    def get_average_depth(self): return self.d
    def get_total_water_volume(self): return self.v
class _Op:
    def __init__(self, d, v=1e6): self.inlet = _Inlet(d, v); self.Q = None
    def set_Q(self, q): self.Q = q
class _Backend:
    def __init__(self, heads): self.heads = np.asarray(heads, float); self.got = None
    def get_heads(self): return self.heads
    def step(self, Q, dt): self.got = np.array(Q)
    def anuga_flux(self, Q, dt): return -np.asarray(Q)

def _coupler(heads, depths, gates):
    ops = [_Op(d) for d in depths]
    be = _Backend(heads)
    c = Coupler(ops, beds=[10.0] * len(ops), weir_lengths=[2.0] * len(ops),
                manhole_areas=[1.0] * len(ops), backend=be, g=9.81, outflow_only=gates)
    return c, be

def test_gate_stops_inflow_from_the_surface():
    # 0.5 m of water over an empty pipe (head below the bed): free weir inflow
    c, be = _coupler(heads=[9.0, 9.0], depths=[0.5, 0.5], gates=[False, True])
    q = c.step(1.0).Q_in
    assert q[0] > 0.0          # ungated pit takes water in
    assert q[1] == 0.0         # gated pit does not
    assert be.got[1] == 0.0

def test_gate_lets_the_network_discharge():
    # pipe head 1 m above a dry surface: surcharge out, gate or not
    c, _ = _coupler(heads=[11.0, 11.0], depths=[0.0, 0.0], gates=[False, True])
    q = c.step(1.0).Q_in
    assert q[0] < 0.0 and q[1] == pytest.approx(q[0])

def test_gate_closed_when_surface_above_pipe_head():
    # orifice inflow (surface 10.5, head 10.2): gated pit passes nothing either way
    c, _ = _coupler(heads=[10.2, 10.2], depths=[0.5, 0.5], gates=[False, True])
    q = c.step(1.0).Q_in
    assert q[0] > 0.0 and q[1] == 0.0

def test_default_is_no_gates():
    c, _ = _coupler(heads=[9.0], depths=[0.5], gates=None)
    assert not c.outflow_only.any() and c.step(1.0).Q_in[0] > 0.0

def test_wrong_length_refused():
    with pytest.raises(ValueError, match="one value per inlet"):
        _coupler(heads=[9.0, 9.0], depths=[0.5, 0.5], gates=[True])
