"""[LOSSES]: conduit entry/exit losses reach pipedream as C_uk / C_dk.

Without them pipedream applies its own default, 2.23 at BOTH ends of every
conduit, which its numba solver reads as 2.23 velocity heads lost at each end
(4.46 per conduit) whatever the .inp says. The pipedream test holds a full pipe
between two fixed heads and compares the flow with the head-loss equation
    dH = (K_entry + K_exit + 2 g n^2 L / R^(4/3)) V^2 / 2g.
"""
import warnings

import numpy as np
import pandas as pd
import pytest

from anuga_drainage.inp import read_inp, inp_to_pipedream
from anuga_drainage.factory import pipe_end_losses_for

D, L, N = 0.6, 50.0, 0.013


def _inp(tmp_path, losses=""):
    p = tmp_path / "net.inp"
    p.write_text(f"""[OPTIONS]
FLOW_UNITS CMS
[JUNCTIONS]
J1  0.0  5  0  0  0
J2 -0.1  5  0  0  0
[CONDUITS]
C1  J1  J2  {L}  {N}  0  0  0  0
[XSECTIONS]
C1  CIRCULAR  {D}  0  0  0  1
{losses}
[COORDINATES]
J1  0   0
J2  {L} 0
""")
    return str(p)


def test_losses_are_read_into_C_uk_C_dk(tmp_path):
    sj, sl = inp_to_pipedream(read_inp(_inp(tmp_path, "[LOSSES]\n;link entry exit avg flap\nC1  1.5  0.5  0  NO")))
    assert sl.loc[0, "C_uk"] == 1.5 and sl.loc[0, "C_dk"] == 0.5


def test_no_losses_means_zero_not_pipedreams_default(tmp_path):
    sj, sl = inp_to_pipedream(read_inp(_inp(tmp_path)))
    assert sl.loc[0, "C_uk"] == 0.0 and sl.loc[0, "C_dk"] == 0.0


def test_kavg_and_flap_gates_are_named_in_a_warning(tmp_path):
    with pytest.warns(UserWarning, match=r"Kavg.*C1"):
        inp_to_pipedream(read_inp(_inp(tmp_path, "[LOSSES]\nC1  0  0  0.3  NO")))
    with pytest.warns(UserWarning, match=r"flap gates.*C1"):
        inp_to_pipedream(read_inp(_inp(tmp_path, "[LOSSES]\nC1  0  0  0  YES")))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        inp_to_pipedream(read_inp(_inp(tmp_path, "[LOSSES]\nC1  1  1  0  NO")))


def test_pure_python_solver_gets_discharge_coefficients():
    sl = pd.DataFrame({"C_uk": [0.0, 4.0], "C_dk": [1.0, 0.25]})
    Pure = type("SuperLink", (), {"__module__": "pipedream_solver.superlink"})
    Numba = type("nSuperLink", (), {"__module__": "pipedream_solver.nsuperlink"})
    assert pipe_end_losses_for(Numba, sl) is sl                     # numba: loss coefficients as they are
    out = pipe_end_losses_for(Pure, sl)                             # pure Python: C = 1/sqrt(K)
    assert out["C_uk"].tolist() == [1e6, 0.5] and out["C_dk"].tolist() == [1.0, 2.0]
    assert sl["C_uk"].tolist() == [0.0, 4.0]                        # the input is not changed


@pytest.mark.parametrize("losses,k_in,k_out", [
    ("", 0.0, 0.0),
    ("[LOSSES]\nC1  1.5  0  0  NO", 1.5, 0.0),
    ("[LOSSES]\nC1  4.5  0  0  NO", 4.5, 0.0),
    ("[LOSSES]\nC1  1.5  1.5  0  NO", 1.5, 1.5),
])
def test_full_pipe_flow_matches_the_head_loss_equation(tmp_path, losses, k_in, k_out):
    hyd = pytest.importorskip("pipedream_solver.hydraulics")
    if hyd.SuperLink.__module__ != "pipedream_solver.nsuperlink":
        pytest.skip("needs pipedream's numba solver")
    H1, H2 = 3.0, 2.5                     # both well above the crown: the pipe runs full
    sj, sl = inp_to_pipedream(read_inp(_inp(tmp_path, losses)), h_0=2.0)
    sj["bc"] = True
    link = hyd.SuperLink(pipe_end_losses_for(hyd.SuperLink, sl), sj, internal_links=6)
    for _ in range(20000):
        link.step(H_bc=np.array([H1, H2]), dt=0.01)
    A, R = np.pi * D ** 2 / 4, D / 4
    friction = 2 * 9.81 * N ** 2 * L / R ** (4 / 3)
    expected = A * np.sqrt(2 * 9.81 * (H1 - H2) / (k_in + k_out + friction))
    assert float(np.asarray(link.Q_uk)[0]) == pytest.approx(expected, rel=1e-3)
