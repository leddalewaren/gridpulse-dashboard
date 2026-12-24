# GridPulse — Live Demo Script
# Run: python notebooks/demo.py (from gridpulse/ directory)

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box
from rich.columns import Columns
import time
import io

console = Console()

def header():
    console.print()
    console.print(Panel.fit(
        "[bold green]GridPulse[/bold green]  [dim]v0.1[/dim]\n"
        "[dim]Real-time US Grid Intelligence Platform[/dim]",
        border_style="green",
        padding=(0, 4),
    ))
    console.print()

def section(title: str):
    dashes = "-" * max(0, 58 - len(title))
    console.print(f"\n[bold white]-- {title} [dim]{dashes}[/dim][/bold white]")

def main():
    header()

    from gridpulse import GridPulse
    gp = GridPulse()

    # ── 1. Renewable Summary ───────────────────────────────────────────
    section("Live Renewable Generation by ISO")
    with console.status("[dim]Fetching EIA real-time data...[/dim]"):
        df = gp.renewable_summary()

    t = Table(box=box.ROUNDED, show_header=True, header_style="bold cyan", border_style="grey23")
    t.add_column("ISO", style="bold white", width=8)
    t.add_column("Total Gen", justify="right", width=11)
    t.add_column("Renewable %", justify="right", width=13)
    t.add_column("Carbon-Free %", justify="right", width=14)
    t.add_column("Bar", width=22)

    for _, row in df.iterrows():
        pct = row["renewable_pct"]
        bar_len = int(pct / 5)
        color = "green" if pct >= 50 else "yellow" if pct >= 25 else "red"
        filled = "#" * bar_len
        empty = "." * (20 - bar_len)
        bar = f"[{color}]{filled}[/{color}][dim]{empty}[/dim]"
        t.add_row(
            row["iso"].upper(),
            f"{row['total_mwh']/1000:.1f} GW",
            f"[{color}]{pct}%[/{color}]",
            f"{row['carbon_free_pct']}%",
            bar,
        )

    console.print(t)

    # ── 2. Fuel Mix Snapshot ───────────────────────────────────────────
    section("Current Fuel Mix — All ISOs (latest hour)")
    with console.status("[dim]Pulling fuel mix data...[/dim]"):
        fm = gp.fuel_mix(iso="all", hours=2)

    latest = fm[fm["datetime"] == fm.groupby("iso")["datetime"].transform("max")]
    pivot = (
        latest.groupby("fuel")["mwh"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    pivot["gw"] = (pivot["mwh"] / 1000).round(1)

    t2 = Table(box=box.SIMPLE, header_style="bold cyan")
    t2.add_column("Fuel Source", style="white", width=20)
    t2.add_column("Total GW", justify="right", width=12)
    t2.add_column("Share", justify="right", width=8)

    total_gw = pivot["gw"].sum()
    FUEL_COLORS = {
        "Solar": "yellow", "Wind": "cyan", "Hydro": "blue",
        "Nuclear": "purple", "Natural Gas": "orange1", "Coal": "grey58",
        "Biomass": "green3", "Geothermal": "deep_pink3",
    }
    for _, row in pivot.iterrows():
        color = FUEL_COLORS.get(row["fuel"], "white")
        share = f"{row['gw']/total_gw*100:.1f}%"
        t2.add_row(f"[{color}]{row['fuel']}[/{color}]", f"{row['gw']}", share)

    console.print(t2)

    # ── 3. Load vs Forecast ────────────────────────────────────────────
    section("Real-Time Demand by ISO (latest hour)")
    with console.status("[dim]Pulling load data...[/dim]"):
        ld = gp.load(iso="all", hours=2)

    actual = ld[ld["type"].str.lower().str.contains("^demand$", regex=True, na=False)]
    latest_load = actual[actual["datetime"] == actual.groupby("iso")["datetime"].transform("max")]
    latest_load = latest_load.sort_values("mw", ascending=False)

    t3 = Table(box=box.SIMPLE, header_style="bold cyan")
    t3.add_column("ISO", style="bold white", width=8)
    t3.add_column("Demand (GW)", justify="right", width=14)

    for _, row in latest_load.iterrows():
        t3.add_row(row["iso"].upper(), f"{row['mw']/1000:.1f}")

    console.print(t3)

    # ── 4. Queue Stats (fast summary without download) ─────────────────
    section("Interconnection Queue Preview")
    console.print("[dim]  (Full download takes ~20s — run gridpulse queue --stats for complete data)[/dim]")
    console.print()
    console.print("  [bold white]Why this matters:[/bold white]")
    console.print("  • Over [green]2,600 GW[/green] of clean energy is waiting in US interconnection queues")
    console.print("  • Average wait time has grown from [yellow]3 years[/yellow] to [red]5+ years[/red]")
    console.print("  • Solar + storage is [cyan]~75%[/cyan] of all queued capacity")
    console.print("  • GridPulse normalizes queue data across all ISOs — nobody else does this cleanly")
    console.print()

    # ── 5. Dashboard CTA ──────────────────────────────────────────────
    console.print(Panel(
        "[bold green]Dashboard running at:[/bold green]  http://127.0.0.1:8000\n\n"
        "[dim]gridpulse fuel-mix --iso caiso\n"
        "gridpulse renewable\n"
        "gridpulse queue --tech solar --stats\n"
        "gridpulse serve[/dim]",
        title="[bold]GridPulse CLI + Dashboard[/bold]",
        border_style="green",
        padding=(1, 2),
    ))
    console.print()

if __name__ == "__main__":
    main()
