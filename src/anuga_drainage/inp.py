"""Parse SWMM ``.inp`` network files and convert them to pipedream DataFrames.

SWMM's ``.inp`` is the de-facto standard sewer-network format; pipedream has no
file format of its own (its networks are pandas DataFrames). This module reads
the network sections of a ``.inp`` and maps them onto pipedream's
``superjunctions`` / ``superlinks`` tables, so a single ``.inp`` can drive
either the SWMM or the pipedream coupling backend (and both then model the
*same* sewer).

Pure parsing/mapping — no ANUGA or pyswmm needed, so it is unit-testable
standalone, like ``read_inp_coordinates``.
"""
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# SWMM 5 ``.inp`` section -> column names. Rows may omit trailing optional
# fields (padded with None); only the columns we map are named.
_SECTION_COLUMNS = {
    "JUNCTIONS":   ["name", "elevation", "max_depth", "init_depth", "sur_depth", "aponded"],
    "OUTFALLS":    ["name", "elevation", "type", "stage_data", "gated", "route_to"],
    "CONDUITS":    ["name", "from_node", "to_node", "length", "roughness",
                    "in_offset", "out_offset", "init_flow", "max_flow"],
    "XSECTIONS":   ["link", "shape", "geom1", "geom2", "geom3", "geom4", "barrels", "culvert"],
    "LOSSES":      ["link", "kentry", "kexit", "kavg", "flap_gate", "seepage"],
    "COORDINATES": ["node", "x", "y"],
}
_NUMERIC = {
    "JUNCTIONS":   ["elevation", "max_depth", "init_depth", "sur_depth", "aponded"],
    "OUTFALLS":    ["elevation"],
    "CONDUITS":    ["length", "roughness", "in_offset", "out_offset", "init_flow", "max_flow"],
    "XSECTIONS":   ["geom1", "geom2", "geom3", "geom4", "barrels"],
    "LOSSES":      ["kentry", "kexit", "kavg", "seepage"],
    "COORDINATES": ["x", "y"],
}

# SWMM XSECTION shape -> pipedream geometry name. Common shapes map 1:1; SWMM
# shapes with no pipedream equivalent (EGG, HORSESHOE, ...) raise on conversion.
SHAPE_MAP = {
    "CIRCULAR":      "circular",
    "FORCE_MAIN":    "force_main",
    "RECT_CLOSED":   "rect_closed",
    "RECT_OPEN":     "rect_open",
    "TRAPEZOIDAL":   "trapezoidal",
    "TRIANGULAR":    "triangular",
    "PARABOLIC":     "parabolic",
    "HORIZ_ELLIPSE": "elliptical",
    "VERT_ELLIPSE":  "elliptical",
    "ELLIPTICAL":    "elliptical",   # non-standard alias some tools emit
    "IRREGULAR":     "irregular",
}

# SWMM [OPTIONS] FLOW_UNITS. The metric ones (CMS, LPS, MLD) put every length in
# metres; the US ones put every length in feet. ANUGA works in metres, so a US
# file would be read as if its feet were metres -- refused, never guessed.
SI_FLOW_UNITS = ("CMS", "LPS", "MLD")
US_FLOW_UNITS = ("CFS", "GPM", "MGD")

# Default Preissmann-slot width (ratio of diameter) for force mains — pipedream's
# force_main g2, which has no SWMM geometry counterpart (SWMM Geom2 is roughness).
_FORCE_MAIN_SLOT = 0.01
# The same slot for every closed conduit (CIRCULAR g2, RECT_CLOSED g3). Given 0,
# pipedream uses 0.001 of the width, and a pipe running full at one end and
# nearly dry at the other then blows up (tests/test_closed_conduits.py).
_CLOSED_SLOT = 0.01


def _shape_geometry(swmm_shape, g1, g2, g3, g4):
    """Map SWMM XSECTION ``Geom1..4`` to pipedream ``g1..g4`` for ``swmm_shape``.

    Most shapes are positional (height/width), but pipedream parametrises
    triangular/trapezoidal channels by side slope ``m`` while SWMM gives a top
    width / two bank slopes, and pipedream's force_main ``g2`` is a slot ratio,
    not SWMM's roughness. Returns ``(g1, g2, g3, g4)`` for pipedream.
    """
    if swmm_shape == "CIRCULAR":
        return g1, _CLOSED_SLOT, 0.0, 0.0              # diameter; Preissmann slot
    if swmm_shape == "FORCE_MAIN":
        return g1, _FORCE_MAIN_SLOT, 0.0, 0.0          # diameter; SWMM Geom2 (roughness) dropped
    if swmm_shape == "RECT_CLOSED":
        return g1, g2, _CLOSED_SLOT, 0.0               # height, width; Preissmann slot
    if swmm_shape in ("RECT_OPEN", "PARABOLIC",
                      "HORIZ_ELLIPSE", "VERT_ELLIPSE", "ELLIPTICAL"):
        return g1, g2, 0.0, 0.0                        # height, width (direct)
    if swmm_shape == "TRIANGULAR":
        m = g2 / (2.0 * g1) if g1 else 0.0             # SWMM top width -> pipedream slope
        return g1, m, 0.0, 0.0
    if swmm_shape == "TRAPEZOIDAL":
        return g1, g2, (g3 + g4) / 2.0, 0.0            # height, base, mean of the two bank slopes
    if swmm_shape == "IRREGULAR":
        raise NotImplementedError(
            "IRREGULAR cross-sections need [TRANSECTS] + pipedream transects (not yet supported)")
    raise ValueError(f"SWMM shape {swmm_shape!r} has no pipedream equivalent")


@dataclass
class InpNetwork:
    """Parsed SWMM ``.inp`` network sections (each a DataFrame)."""
    junctions: pd.DataFrame
    outfalls: pd.DataFrame
    conduits: pd.DataFrame
    xsections: pd.DataFrame
    coordinates: pd.DataFrame
    losses: pd.DataFrame = field(default_factory=lambda: pd.DataFrame(
        columns=_SECTION_COLUMNS["LOSSES"]))
    options: dict = field(default_factory=dict)   # [OPTIONS] key -> value (keys upper-case)

    @property
    def flow_units(self):
        """``FLOW_UNITS`` from ``[OPTIONS]`` (upper-case), or ``None`` if absent."""
        v = self.options.get("FLOW_UNITS")
        return v.upper() if v else None

    @property
    def link_offsets(self):
        """``LINK_OFFSETS`` from ``[OPTIONS]``: ``"DEPTH"`` (SWMM's default) or ``"ELEVATION"``."""
        return (self.options.get("LINK_OFFSETS") or "DEPTH").upper()


def check_si_units(inp, source="the .inp"):
    """Raise ``ValueError`` if ``inp`` is in US units (feet), which ANUGA cannot use.

    A file with no ``FLOW_UNITS`` is accepted as metric, as it always has been here
    (note SWMM itself defaults to CFS in that case).
    """
    units = inp.flow_units
    if units in US_FLOW_UNITS:
        raise ValueError(
            f"{source}: FLOW_UNITS {units} is a US unit, so its lengths and levels are in "
            f"feet; ANUGA works in metres. Re-save the network in SI units "
            f"({', '.join(SI_FLOW_UNITS)}).")
    if units is not None and units not in SI_FLOW_UNITS:
        raise ValueError(f"{source}: unknown FLOW_UNITS {units!r}")


def _read_sections(inp_path):
    """Return ``{SECTION: [row_tokens, ...]}`` for every ``[SECTION]``."""
    sections, current = {}, None
    with open(inp_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith(";"):
                continue
            if s.startswith("["):
                current = s.strip("[]").upper()
                sections.setdefault(current, [])
                continue
            if current is not None:
                sections[current].append(s.split())
    return sections


def _section_df(rows, columns, numeric):
    padded = [list(r[:len(columns)]) + [None] * (len(columns) - len(r)) for r in rows]
    df = pd.DataFrame(padded, columns=columns)
    for c in numeric:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def read_inp(inp_path):
    """Parse the network sections of a SWMM ``.inp`` into an :class:`InpNetwork`."""
    sec = _read_sections(inp_path)
    options = {r[0].upper(): " ".join(r[1:]) for r in sec.get("OPTIONS", []) if r}
    return InpNetwork(**{
        attr: _section_df(sec.get(name, []), _SECTION_COLUMNS[name], _NUMERIC[name])
        for attr, name in [("junctions", "JUNCTIONS"), ("outfalls", "OUTFALLS"),
                           ("conduits", "CONDUITS"), ("xsections", "XSECTIONS"),
                           ("losses", "LOSSES"), ("coordinates", "COORDINATES")]
    }, options=options)


def _f(x, default=0.0):
    return default if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def inp_to_pipedream(inp, manhole_area=1.0, pit_area=1e-4, h_0=1e-5,
                     cap_max_depth=False):
    """Build pipedream ``(superjunctions, superlinks)`` DataFrames from a ``.inp``.

    A ``.inp`` doesn't carry a few pipedream-only parameters, so these are
    sensible, overridable defaults:

    - ``manhole_area`` — superjunction functional-storage surface area (curve ``c``):
      a scalar, or one value per ``[JUNCTIONS]`` row (outfalls, which are held at a
      fixed head, then take the mean);
    - ``pit_area``     — superlink internal-junction storage area ``A_s``. pipedream
      adds it as water surface at EVERY internal point of every conduit, full
      or not, so it is storage the network does not have; keep it tiny (a
      1 m2 value gave a drowned 375 mm pipe several times its real storage and
      made an empty pipe fed at one end blow up);
    - ``h_0``          — initial depth where the ``.inp`` gives none.

    ``cap_max_depth`` (default ``False``) controls the superjunction ``max_depth``.
    SWMM *floods* above a node's MaxDepth (water returns to the surface, mass
    conserved); pipedream has no flooding model and instead **caps the head at
    ``max_depth`` and silently loses the surcharge**. So by default the
    superjunctions are uncapped (``max_depth=inf``) and surcharge is left to the
    coupling to push back onto the 2D surface (``calculate_Q`` reverses when the
    pipe head exceeds the surface). Set ``cap_max_depth=True`` to honour the
    ``.inp`` MaxDepth (and accept the associated loss).

    Link offsets follow ``[OPTIONS] LINK_OFFSETS``: with ``ELEVATION`` the
    ``.inp`` gives each conduit end as an absolute level, converted here to
    pipedream's height above the node invert (an omitted ``*`` offset, or one
    below the invert, sits at the invert, as in SWMM). A file in US units is
    refused rather than mis-read.

    A conduit with ``Barrels`` N > 1 (SWMM's identical pipes side by side)
    becomes N identical, parallel superlinks between the same two
    superjunctions, named ``<link>#1`` .. ``<link>#N`` (a one-barrel conduit
    keeps its own name). A barrel count that is not a whole number >= 1 is
    refused.

    Outfalls become **boundary** superjunctions (``bc=True``). ``internal_links``
    is a ``SuperLink()`` constructor kwarg (not a column), so pass it there.

    ``[LOSSES]``: each conduit's entry and exit loss coefficients (head loss
    ``K V^2/2g`` at that end) become the superlink columns ``C_uk`` / ``C_dk``,
    and a conduit with no ``[LOSSES]`` row gets 0, as in SWMM. Without these
    columns pipedream uses its own default, 2.23 (``1/0.67^2``), which its numba
    solver (``nsuperlink``, the one ``pipedream_solver.hydraulics`` provides when
    numba is installed) applies as a loss of 2.23 velocity heads at BOTH ends of
    every conduit. The values here are in that solver's form; pipedream's
    pure-Python ``superlink`` reads ``C`` as a discharge coefficient instead
    (loss ``V^2/(2 g C^2)``), and :func:`couple_from_inp` converts them for it.
    SWMM's average loss along the conduit (``Kavg``) and flap gates have no
    pipedream equivalent: they are ignored with a warning naming the conduits.
    """
    check_si_units(inp)
    nj = len(inp.junctions)
    if np.ndim(manhole_area) and np.size(manhole_area) != nj:
        raise ValueError(f"manhole_area has {np.size(manhole_area)} values for {nj} junctions")
    areas = np.broadcast_to(np.asarray(manhole_area, dtype=float), (nj,)) if nj else np.zeros(0)
    outfall_area = float(areas.mean()) if nj else float(np.mean(manhole_area))

    # Node table: junctions first, then outfalls; each gets a sequential id.
    nodes = []  # (name, z_inv, h_0, bc, max_depth, storage area)
    for _, r in inp.junctions.iterrows():
        d = _f(r["init_depth"], h_0) or h_0
        md = r["max_depth"]
        md = (float(md) if cap_max_depth and md and not np.isnan(md) and md > 0
              else np.inf)
        nodes.append((r["name"], _f(r["elevation"]), d, False, md, float(areas[len(nodes)])))
    for _, r in inp.outfalls.iterrows():
        nodes.append((r["name"], _f(r["elevation"]), h_0, True, np.inf, outfall_area))
    name_to_id = {n[0]: i for i, n in enumerate(nodes)}

    coords = inp.coordinates.set_index("node") if len(inp.coordinates) else None

    def xy(name):
        if coords is not None and name in coords.index:
            return _f(coords.loc[name, "x"]), _f(coords.loc[name, "y"])
        return 0.0, 0.0

    superjunctions = pd.DataFrame({
        "name": [n[0] for n in nodes],
        "id": list(range(len(nodes))),
        "z_inv": [n[1] for n in nodes],
        "h_0": [n[2] for n in nodes],
        "bc": [n[3] for n in nodes],
        "storage": ["functional"] * len(nodes),
        "a": [0.0] * len(nodes),
        "b": [0.0] * len(nodes),
        "c": [n[5] for n in nodes],
        "max_depth": [n[4] for n in nodes],
        "map_x": [xy(n[0])[0] for n in nodes],
        "map_y": [xy(n[0])[1] for n in nodes],
    })

    xs = inp.xsections.set_index("link") if len(inp.xsections) else None
    losses = getattr(inp, "losses", None)
    ls = (losses.drop_duplicates("link", keep="last").set_index("link")
          if losses is not None and len(losses) else None)
    if ls is not None:
        kavg = [str(k) for k in ls.index if _f(ls.loc[k, "kavg"]) != 0.0]
        flap = [str(k) for k in ls.index if str(ls.loc[k, "flap_gate"]).upper() == "YES"]
        if kavg:
            warnings.warn(f"[LOSSES] Kavg (a loss along the conduit) has no pipedream "
                          f"equivalent and is ignored for: {', '.join(kavg)}", stacklevel=2)
        if flap:
            warnings.warn(f"[LOSSES] flap gates have no pipedream equivalent and are "
                          f"ignored for: {', '.join(flap)}", stacklevel=2)

    def k_end(link, col):
        return _f(ls.loc[link, col]) if ls is not None and link in ls.index else 0.0

    rows = []
    for _, c in inp.conduits.iterrows():
        link = c["name"]
        if xs is None or link not in xs.index:
            raise ValueError(f"conduit {link!r} has no [XSECTIONS] entry")
        shape_raw = str(xs.loc[link, "shape"]).upper()
        if shape_raw not in SHAPE_MAP:
            raise ValueError(
                f"conduit {link!r}: SWMM shape {shape_raw!r} has no pipedream equivalent")
        for end in ("from_node", "to_node"):
            if c[end] not in name_to_id:
                raise ValueError(f"conduit {link!r}: node {c[end]!r} is not a junction/outfall")
        barrels = _f(xs.loc[link, "barrels"], 1.0)
        if np.isnan(barrels) or barrels == 0:
            barrels = 1.0                       # omitted: SWMM's default of one barrel
        if barrels < 1 or barrels != int(barrels):
            raise ValueError(f"conduit {link!r}: Barrels must be a whole number >= 1, got {barrels:g}")
        barrels = int(barrels)
        in_off, out_off = _f(c["in_offset"]), _f(c["out_offset"])
        if inp.link_offsets == "ELEVATION":
            # absolute levels -> height above each end's node invert; '*' reads as NaN -> invert
            # (0.0 is a real level here, so test the raw value for '*', not _f's 0)
            def _above(raw, node):
                if raw is None or (isinstance(raw, float) and np.isnan(raw)):
                    return 0.0
                return max(0.0, float(raw) - nodes[name_to_id[node]][1])
            in_off = _above(c["in_offset"], c["from_node"])
            out_off = _above(c["out_offset"], c["to_node"])
        try:
            g1, g2, g3, g4 = _shape_geometry(
                shape_raw, _f(xs.loc[link, "geom1"]), _f(xs.loc[link, "geom2"]),
                _f(xs.loc[link, "geom3"]), _f(xs.loc[link, "geom4"]))
        except (ValueError, NotImplementedError) as e:
            raise type(e)(f"conduit {link!r}: {e}") from None
        for b in range(barrels):
            rows.append({
                "name": link if barrels == 1 else f"{link}#{b + 1}", "id": len(rows),
                "sj_0": name_to_id[c["from_node"]], "sj_1": name_to_id[c["to_node"]],
                "in_offset": in_off, "out_offset": out_off,
                "dx": _f(c["length"]), "n": _f(c["roughness"]),
                "shape": SHAPE_MAP[shape_raw],
                "g1": g1, "g2": g2, "g3": g3, "g4": g4,
                "Q_0": _f(c["init_flow"]) / barrels, "h_0": h_0,
                "ctrl": False, "A_s": float(pit_area), "A_c": 0.0, "C": 0.0,
                "C_uk": k_end(link, "kentry"), "C_dk": k_end(link, "kexit"),
            })
    superlinks = pd.DataFrame(rows)
    return superjunctions, superlinks
