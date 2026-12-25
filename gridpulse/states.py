"""The states: their names, their grid region, and which wholesale prices matter there.

A state has the prices of the market that serves most of it. Some are shared: eastern North Dakota is in
MISO and the west in SPP, for example. States that are missing here have no wholesale market with public
prices, such as Florida, Georgia and Washington.
"""

from __future__ import annotations

# state -> (market, zones or hubs closest to it). No zones means that all of the market's zones count.
STATE_PRICES: dict[str, tuple[str, tuple[str, ...]]] = {
    "CA": ("caiso", ()),
    "TX": ("ercot", ()),
    "NY": ("nyiso", ()),
    # New England has one zone per state, and three for Massachusetts
    "CT": ("isone", ("Connecticut",)),
    "MA": (
        "isone",
        ("Northeast Massachusetts and Boston", "Southeast Massachusetts", "West and Central Massachusetts"),
    ),
    "ME": ("isone", ("Maine",)),
    "NH": ("isone", ("New Hampshire",)),
    "RI": ("isone", ("Rhode Island",)),
    "VT": ("isone", ("Vermont",)),
    # PJM's zones follow the utilities
    "DC": ("pjm", ("Washington DC (DC, MD)",)),
    "DE": ("pjm", ("Delmarva (DE, MD)",)),
    "IL": ("pjm", ("Chicago (IL)",)),
    "KY": ("pjm", ("East Kentucky", "Cincinnati (OH, KY)")),
    "MD": ("pjm", ("Baltimore (MD)", "Washington DC (DC, MD)", "Allegheny Power (WV, PA, MD)")),
    "NJ": ("pjm", ("Newark (NJ)", "Central New Jersey", "Atlantic City Electric (NJ)", "Rockland Electric (NJ)")),
    "OH": ("pjm", ("FirstEnergy Ohio", "AEP (OH, WV, IN, VA)", "Cincinnati (OH, KY)", "Dayton (OH)")),
    "PA": (
        "pjm",
        (
            "Philadelphia (PA)",
            "Pittsburgh (PA)",
            "Allentown and Scranton (PA)",
            "Reading and York (PA)",
            "Northern Pennsylvania",
        ),
    ),
    "VA": ("pjm", ("Dominion (VA)", "AEP (OH, WV, IN, VA)")),
    "WV": ("pjm", ("AEP (OH, WV, IN, VA)", "Allegheny Power (WV, PA, MD)")),
    # MISO and SPP publish hubs, so a state gets the nearest one
    "AR": ("miso", ("Arkansas Hub",)),
    "IA": ("miso", ("Minnesota Hub",)),
    "IN": ("miso", ("Indiana Hub",)),
    "LA": ("miso", ("Louisiana Hub",)),
    "MI": ("miso", ("Michigan Hub",)),
    "MN": ("miso", ("Minnesota Hub",)),
    "MO": ("miso", ("Illinois Hub",)),
    "MS": ("miso", ("Mississippi Hub",)),
    "ND": ("miso", ("Minnesota Hub",)),
    "SD": ("spp", ("North Hub",)),
    "WI": ("miso", ("Minnesota Hub",)),
    "KS": ("spp", ("North Hub", "South Hub")),
    "NE": ("spp", ("North Hub",)),
    "OK": ("spp", ("South Hub",)),
    # SPP's market in the Rocky Mountains began in April 2026 and covers parts of these states
    "CO": ("spp", ("West Hub (Rockies)",)),
    "UT": ("spp", ("West Hub (Rockies)",)),
    "WY": ("spp", ("West Hub (Rockies)",)),
}

# state -> the region whose demand the map shows there: the one that serves the largest part of the state
STATE_REGION: dict[str, str] = {
    **dict.fromkeys(("CA",), "caiso"),
    **dict.fromkeys(("TX",), "ercot"),
    **dict.fromkeys(("NY",), "nyiso"),
    **dict.fromkeys(("CT", "MA", "ME", "NH", "RI", "VT"), "isone"),
    **dict.fromkeys(("DC", "DE", "KY", "MD", "NJ", "OH", "PA", "VA", "WV"), "pjm"),
    **dict.fromkeys(("AR", "IA", "IL", "IN", "LA", "MI", "MN", "MO", "MS", "ND", "WI"), "miso"),
    **dict.fromkeys(("KS", "NE", "OK", "SD"), "spp"),
    **dict.fromkeys(("ID", "OR", "WA"), "bpa"),
    **dict.fromkeys(("AL", "GA"), "soco"),
    **dict.fromkeys(("TN",), "tva"),
    **dict.fromkeys(("NC", "SC"), "duk"),
    **dict.fromkeys(("FL",), "fpl"),
    **dict.fromkeys(("AZ",), "azps"),
    **dict.fromkeys(("NV",), "nevp"),
    **dict.fromkeys(("UT", "WY"), "pace"),
    **dict.fromkeys(("CO",), "psco"),
    **dict.fromkeys(("MT",), "nwmt"),
}  # New Mexico, Alaska and Hawaii are served by none of the 18 regions

STATE_NAMES: dict[str, str] = dict(
    pair.split(":")
    for pair in (
        "AL:Alabama AK:Alaska AZ:Arizona AR:Arkansas CA:California CO:Colorado CT:Connecticut DE:Delaware "
        "DC:Washington_DC FL:Florida GA:Georgia HI:Hawaii ID:Idaho IL:Illinois IN:Indiana IA:Iowa KS:Kansas "
        "KY:Kentucky LA:Louisiana ME:Maine MD:Maryland MA:Massachusetts MI:Michigan MN:Minnesota MS:Mississippi "
        "MO:Missouri MT:Montana NE:Nebraska NV:Nevada NH:New_Hampshire NJ:New_Jersey NM:New_Mexico NY:New_York "
        "NC:North_Carolina ND:North_Dakota OH:Ohio OK:Oklahoma OR:Oregon PA:Pennsylvania RI:Rhode_Island "
        "SC:South_Carolina SD:South_Dakota TN:Tennessee TX:Texas UT:Utah VT:Vermont VA:Virginia WA:Washington "
        "WV:West_Virginia WI:Wisconsin WY:Wyoming"
    ).split()
)
STATE_NAMES = {code: name.replace("_", " ") for code, name in STATE_NAMES.items()}
