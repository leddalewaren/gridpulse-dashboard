"""The command line: gridpulse <command> [options]"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import click
from rich import box
from rich.console import Console
from rich.table import Table

from . import __version__, fuels
from ._time import age_text
from .queue import URLS
from .regions import EVERYWHERE, region_key

console = Console()
_region = click.option("--iso", default="all", show_default=True, help="A region such as caiso, or all")
_csv = click.option("--csv", is_flag=True, help="Print plain CSV instead of a table")


@contextmanager
def _grid(doing: str):
    """A GridPulse client that is always closed. Trouble becomes one clear line, not a page of code."""
    from .client import GridPulse

    try:
        with GridPulse() as gp, Console(stderr=True).status(doing):
            yield gp
    except (RuntimeError, ValueError) as error:
        Console(stderr=True).print(f"[red]{error}[/red]", highlight=False)
        sys.exit(1)


def _label(iso: str) -> str:
    return EVERYWHERE[iso].label if iso in EVERYWHERE else str(iso).upper()


def _show(df, table: Table, csv: bool) -> None:
    if csv:
        click.echo(df.to_csv(index=False), nl=False)
    elif df.empty:
        console.print("Nothing found.")
    else:
        console.print(table)


@click.group()
@click.version_option(__version__)
def main():
    """GridPulse: the U.S. power grid, live."""


@main.command("fuel-mix")
@_region
@click.option("--hours", default=0, help="Hourly history instead of right now. In some regions it ends about a day ago")
@_csv
def fuel_mix(iso, hours, csv):
    """What is generating power right now, by fuel (MW)."""
    with _grid("Fetching generation...") as gp:
        df = gp.fuel_mix(iso=iso, hours=hours) if hours else gp.generation_now(iso)
    now = fuels.newest(df)
    wide = now.pivot_table(index="fuel", columns="iso", values="mwh", aggfunc="sum")
    wide = wide.loc[wide.sum(axis=1).sort_values(ascending=False).index]
    table = Table(
        title="Generation by fuel, MW",
        box=box.ROUNDED,
        caption=", ".join(f"{_label(i)}: {age_text(t)}" for i, t in now.groupby("iso")["datetime"].max().items()),
    )
    table.add_column("Fuel", style="bold")
    for column in wide.columns:
        table.add_column(_label(column), justify="right", style="cyan")
    for fuel, row in wide.iterrows():
        table.add_row(fuel, *["" if value != value else f"{value:,.0f}" for value in row])
    _show(df, table, csv)


@main.command("load")
@_region
@_csv
def load(iso, csv):
    """The newest hourly demand, against the operator's forecast and the record."""
    with _grid("Fetching demand...") as gp:
        df = gp.load(iso=iso, hours=4)
    table = Table(title="Demand, MW", box=box.ROUNDED)
    for name, side in (
        ("Region", "left"),
        ("Demand", "right"),
        ("Forecast", "right"),
        ("Of record", "right"),
        ("Reading", "left"),
    ):
        table.add_column(name, justify=side)
    demand = (
        df[df["type"] == "Demand"].sort_values("datetime").groupby("iso").tail(1).sort_values("mw", ascending=False)
    )
    forecast = df[df["type"] != "Demand"].set_index(["iso", "datetime"])["mw"]
    for row in demand.itertuples():
        expected = forecast.get((row.iso, row.datetime))
        table.add_row(
            _label(row.iso),
            f"{row.mw:,.0f}",
            f"{expected:,.0f}" if expected else "",
            f"{row.mw / EVERYWHERE[row.iso].record_mw:.0%}",
            age_text(row.datetime),
        )
    _show(df, table, csv)


@main.command("renewable")
@_region
@_csv
def renewable(iso, csv):
    """Renewable and carbon-free share of what is running now."""
    with _grid("Fetching generation...") as gp:
        df = gp.renewable_summary(iso=iso)
    table = Table(title="Share of generation", box=box.ROUNDED)
    for name, side in (
        ("Region", "left"),
        ("Total GW", "right"),
        ("Renewable", "right"),
        ("Carbon-free", "right"),
        ("CO2 lbs/MWh", "right"),
        ("Reading", "left"),
    ):
        table.add_column(name, justify=side)
    for row in df.itertuples():
        table.add_row(
            _label(row.iso),
            f"{row.total_mwh / 1000:.1f}",
            f"{row.renewable_pct}%",
            f"{row.carbon_free_pct}%",
            f"{row.co2_lbs_mwh:,}",
            age_text(row.datetime),
        )
    _show(df, table, csv)


@main.command("prices")
@_region
@_csv
def prices(iso, csv):
    """The newest wholesale prices by zone or hub, $/MWh."""
    with _grid("Fetching prices...") as gp:
        df = gp.lmp(iso=iso)
    table = Table(title="Wholesale prices, $/MWh", box=box.ROUNDED)
    for name, side in (("Market", "left"), ("Zone", "left"), ("Price", "right"), ("Kind", "left"), ("Reading", "left")):
        table.add_column(name, justify=side)
    for row in df.itertuples():
        table.add_row(_label(row.iso), row.zone, f"{row.lmp:,.2f}", row.market, age_text(row.datetime))
    _show(df, table, csv)


@main.command("queue")
@_region
@click.option("--tech", default=None, help="solar, wind, battery, gas, nuclear, hydro")
@click.option("--state", default=None, help="Nevada or NV")
@click.option("--county", default=None, help="A part of its name, such as Finney")
@click.option("--status", default=None, help="in study, study done, agreement signed, under construction")
@click.option("--min-mw", default=0.0, show_default=True, type=float)
@click.option("--stats", is_flag=True, help="Totals only")
@_csv
def queue(iso, tech, state, county, status, min_mw, stats, csv):
    """Projects waiting to connect to the grid."""
    with _grid("Downloading the operators' lists (up to 30 seconds)...") as gp:
        asked = dict(iso=iso, tech=tech, min_mw=min_mw, status=status, state=state, county=county)
        df, unclear = gp.queue(**asked), gp.queue(**asked, unclear=True)
        totals = gp.projects.stats(df)
        failed = {row["iso"]: row["problem"] for row in gp.projects.coverage() if row["iso"] in URLS and row["problem"]}
    if region_key(iso) != "all":
        failed = {}  # the one list that counts here was read
    for problem in failed.values():  # not among the numbers, where a program would read it as one
        Console(stderr=True).print(f"[yellow]{problem}, so its projects are missing here.[/yellow]", highlight=False)
    open_ones = (
        f"{len(unclear):,} more ({unclear['capacity_mw'].sum() / 1000:,.0f} GW) may belong here too. Their list "
        "doesn't say enough to tell."
    )
    if stats and not csv:
        console.print(
            f"\n[bold]{totals.get('total_projects', 0):,}[/bold] projects, "
            f"[bold]{totals.get('total_mw', 0) / 1000:,.0f} GW[/bold]\n"
        )
        if len(unclear):
            console.print(open_ones + "\n", style="dim", highlight=False)
        for heading, name in (
            ("Status", "status"),
            ("Technology", "technology"),
            ("Planned year", "year"),
            ("Region", "iso"),
            ("State", "state"),
        ):
            table = Table(title=f"By {heading.lower()}", box=box.SIMPLE)
            for column, side in ((heading, "left"), ("Projects", "right"), ("GW", "right")):
                table.add_column(column, justify=side)
            rows, rest = totals[f"by_{name}"][:12], totals[f"by_{name}"][12:]
            if rest:
                rows.append(
                    {name: "all others", **{key: sum(row[key] for row in rest) for key in ("projects", "total_mw")}}
                )
            for row in rows:
                table.add_row(
                    _label(row[name]) if name == "iso" else row[name],
                    f"{row['projects']:,}",
                    f"{row['total_mw'] / 1000:,.1f}",
                )
            console.print(table)
        return
    table = Table(title=f"{len(df):,} projects" + (", largest 50 shown" if len(df) > 50 else ""), box=box.ROUNDED)
    for name, side in (
        ("Region", "left"),
        ("Project", "left"),
        ("Technology", "left"),
        ("MW", "right"),
        ("State", "left"),
        ("Status", "left"),
        ("Queued", "left"),
    ):
        table.add_column(name, justify=side)
    text = lambda value, length=40: "" if value is None or value != value else str(value)[:length]
    for row in df.head(50).to_dict("records"):
        table.add_row(
            _label(row["iso"]),
            text(row.get("project")),
            text(row.get("technology")),
            f"{row['capacity_mw']:,.0f}",
            text(row.get("state")),
            text(row.get("status")),
            text(row.get("queue_date"), 10),
        )
    _show(df, table, csv)
    if len(unclear) and not csv:
        console.print(open_ones, style="dim", highlight=False)
    if not csv and region_key(iso) == "all":  # or "nothing found" in Ohio would read like "nothing planned"
        console.print(
            f"From the lists of {', '.join(_label(key) for key in URLS if key not in failed)}. GridPulse has no list "
            "of Bonneville and of the utilities outside the markets.",
            style="dim",
        )


@main.command("serve")
@click.option("--port", default=8000, show_default=True)
@click.option("--host", default="127.0.0.1", show_default=True, help="0.0.0.0 opens it to your whole network")
def serve(port, host):
    """Start the page in your browser's reach."""
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # `web` sits beside this package
    from .client import GridPulse

    try:
        gp = GridPulse()
    except ValueError as error:
        raise click.ClickException(str(error)) from None
    gp.serve(host=host, port=port)


if __name__ == "__main__":
    main()
