"""GridPulse CLI — gridpulse <command> [options]"""

import click
from rich.console import Console
from rich.table import Table
from rich import box

console = Console()


def _get_gp():
    from .client import GridPulse
    return GridPulse()


@click.group()
@click.version_option("0.1.0")
def main():
    """GridPulse — US grid intelligence platform."""


@main.command("fuel-mix")
@click.option("--iso", default="all", show_default=True, help="ISO name or 'all'")
@click.option("--hours", default=2, show_default=True, help="Hours of data to fetch")
@click.option("--csv", is_flag=True, help="Output raw CSV")
def fuel_mix(iso, hours, csv):
    """Real-time generation fuel mix by ISO."""
    gp = _get_gp()
    with console.status("Fetching fuel mix..."):
        df = gp.fuel_mix(iso=iso, hours=hours)

    if df.empty:
        console.print("[red]No data returned.[/red]")
        return

    if csv:
        click.echo(df.to_csv(index=False))
        return

    # Pivot to latest hour per ISO
    latest = df.groupby("iso")["datetime"].max().reset_index(name="latest_dt")
    df = df.merge(latest, on="iso").query("datetime == latest_dt")
    pivot = df.pivot_table(index="fuel", columns="iso", values="mwh", aggfunc="sum").fillna(0)
    pivot = pivot.round(0).astype(int)

    table = Table(title=f"Fuel Mix — latest hour (MWh)", box=box.ROUNDED, show_lines=False)
    table.add_column("Fuel", style="bold white")
    for col in pivot.columns:
        table.add_column(col.upper(), justify="right", style="cyan")

    for fuel, row in pivot.iterrows():
        table.add_row(str(fuel), *[f"{v:,}" for v in row])

    console.print(table)
    gp.close()


@main.command("load")
@click.option("--iso", default="all", show_default=True, help="ISO name or 'all'")
@click.option("--csv", is_flag=True, help="Output raw CSV")
def load(iso, csv):
    """Current demand and demand forecast by ISO."""
    gp = _get_gp()
    with console.status("Fetching load data..."):
        df = gp.load(iso=iso, hours=4)

    if df.empty:
        console.print("[red]No data returned.[/red]")
        return

    if csv:
        click.echo(df.to_csv(index=False))
        return

    latest = df.groupby(["iso", "type"])["datetime"].max().reset_index(name="latest_dt")
    df = df.merge(latest, on=["iso", "type"]).query("datetime == latest_dt")
    df = df[["iso", "type", "mw"]].sort_values("mw", ascending=False)

    table = Table(title="Load — latest hour (MW)", box=box.ROUNDED)
    table.add_column("ISO", style="bold white")
    table.add_column("Type", style="dim")
    table.add_column("MW", justify="right", style="green")

    for _, row in df.iterrows():
        table.add_row(row["iso"].upper(), row["type"], f"{row['mw']:,.0f}")

    console.print(table)
    gp.close()


@main.command("renewable")
@click.option("--iso", default="all", show_default=True, help="ISO name or 'all'")
def renewable(iso):
    """Renewable generation percentage by ISO."""
    gp = _get_gp()
    with console.status("Computing renewable summary..."):
        df = gp.renewable_summary(iso=iso)

    if df.empty:
        console.print("[red]No data returned.[/red]")
        return

    table = Table(title="Renewable Generation — latest hour", box=box.ROUNDED)
    table.add_column("ISO", style="bold white")
    table.add_column("Total (GW)", justify="right")
    table.add_column("Renewable %", justify="right", style="green")
    table.add_column("Carbon-Free %", justify="right", style="cyan")

    for _, row in df.iterrows():
        pct = row["renewable_pct"]
        color = "green" if pct >= 50 else "yellow" if pct >= 25 else "red"
        table.add_row(
            row["iso"].upper(),
            f"{row['total_mwh']/1000:.1f}",
            f"[{color}]{pct}%[/{color}]",
            f"{row['carbon_free_pct']}%",
        )

    console.print(table)
    gp.close()


@main.command("queue")
@click.option("--iso", default="all", show_default=True)
@click.option("--tech", default=None, help="solar, wind, bess, gas, nuclear, hydro")
@click.option("--min-mw", default=0.0, show_default=True, type=float)
@click.option("--stats", is_flag=True, help="Show aggregate stats only")
@click.option("--csv", is_flag=True, help="Output raw CSV")
def queue(iso, tech, min_mw, stats, csv):
    """Interconnection queue analytics."""
    gp = _get_gp()
    with console.status("Downloading queue data (this may take 20-30 seconds)..."):
        df = gp.queue(iso=iso, tech=tech, min_mw=min_mw)

    if df.empty:
        console.print("[red]No queue data returned.[/red]")
        return

    if csv:
        click.echo(df.to_csv(index=False))
        return

    if stats:
        s = gp._queue.stats(df)
        console.print(f"\n[bold]Queue Stats[/bold]")
        console.print(f"  Total MW in queue: [green]{s.get('total_mw', 0):,.0f} MW[/green]")
        console.print(f"  Total projects:    {s.get('total_projects', 0):,}")
        console.print()
        if "by_technology" in s:
            t = Table(title="By Technology", box=box.SIMPLE)
            t.add_column("Technology")
            t.add_column("Projects", justify="right")
            t.add_column("Total MW", justify="right", style="green")
            for row in s["by_technology"][:10]:
                t.add_row(row["technology"], str(row["projects"]), f"{row['total_mw']:,.0f}")
            console.print(t)
        gp.close()
        return

    table = Table(title=f"Interconnection Queue ({len(df)} projects)", box=box.ROUNDED)
    table.add_column("ISO", style="dim")
    table.add_column("Technology", style="bold white")
    table.add_column("MW", justify="right", style="green")
    table.add_column("State")
    table.add_column("Status", style="dim")
    table.add_column("Queue Date")

    for _, row in df.head(50).iterrows():
        qdate = str(row.get("queue_date", ""))[:10] if pd.notna(row.get("queue_date")) else ""
        table.add_row(
            str(row.get("iso", "")).upper(),
            str(row.get("technology", "")),
            f"{row.get('capacity_mw', 0):,.0f}",
            str(row.get("state", "")),
            str(row.get("status", ""))[:20],
            qdate,
        )

    console.print(table)
    if len(df) > 50:
        console.print(f"[dim]Showing 50 of {len(df)} projects. Use --csv for full export.[/dim]")
    gp.close()


@main.command("serve")
@click.option("--port", default=8000, show_default=True)
@click.option("--host", default="127.0.0.1", show_default=True)
def serve(port, host):
    """Launch the GridPulse web dashboard."""
    import uvicorn
    import sys
    import os

    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
    from web.app import create_app
    from gridpulse.client import GridPulse

    gp = GridPulse()
    app = create_app(gp)
    console.print(f"[green]GridPulse dashboard running at http://{host}:{port}[/green]")
    uvicorn.run(app, host=host, port=port)
