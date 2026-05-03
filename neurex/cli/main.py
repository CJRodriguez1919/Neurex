"""Neurex CLI.

A small command-line tool for the most common operations: listing
supported boards, sanity-checking a hardware connection, recording a
calibration session, training a decoder against a session, and listing
or inspecting registered models.

Implemented as click commands. We use rich for human-friendly output.
"""
from __future__ import annotations

import sys

import click
from rich.console import Console
from rich.table import Table

from neurex import __version__
from neurex.io.board import open_board

console = Console()


@click.group(invoke_without_command=False)
@click.version_option(version=__version__, prog_name="neurex")
@click.option("-v", "--verbose", count=True, help="increase verbosity")
@click.pass_context
def main(ctx: click.Context, verbose: int) -> None:
    """Neurex: open-source brain-computer interface software stack."""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose


@main.command()
def devices() -> None:
    """List supported board types."""
    table = Table(title="Supported board specs")
    table.add_column("Spec", style="cyan")
    table.add_column("Description")
    rows = [
        ("synthetic", "virtual board for tests and dev"),
        ("brainflow:cyton", "OpenBCI Cyton over serial (--serial-port)"),
        ("brainflow:ganglion", "OpenBCI Ganglion"),
        ("brainflow:cyton_daisy", "OpenBCI Cyton+Daisy 16-channel"),
        ("brainflow:muse_2", "Muse 2 over Bluetooth"),
        ("brainflow:muse_s", "Muse S over Bluetooth"),
        ("brainflow:neurosity_crown", "Neurosity Crown"),
        ("brainflow:galea", "OpenBCI Galea"),
        ("lsl", "any LSL EEG outlet (--stream-name)"),
        ("replay", "replay a recorded session (--path)"),
    ]
    for spec, desc in rows:
        table.add_row(spec, desc)
    console.print(table)


@main.command()
@click.option("--board", default="synthetic", help="board spec (see 'neurex devices')")
@click.option("--seconds", type=float, default=2.0, help="duration to sample")
@click.option("--serial-port", default=None, help="serial port for BrainFlow boards")
def check(board: str, seconds: float, serial_port: str | None) -> None:
    """Open a board, sample briefly, report basic stats."""
    kwargs: dict = {}
    if serial_port:
        kwargs["serial_port"] = serial_port
    try:
        b = open_board(board, **kwargs)
    except Exception as exc:
        console.print(f"[red]error:[/red] {exc}")
        sys.exit(1)

    info = b.info
    console.print(f"[bold]board:[/bold] {info.name}")
    console.print(f"  sampling rate: [cyan]{info.sampling_rate_hz:.0f} Hz[/cyan]")
    console.print(
        f"  channels:      [cyan]{len(info.channel_names)}[/cyan] "
        f"({', '.join(info.channel_names)})"
    )
    console.print(f"  notch:         [cyan]{info.notch_frequency_hz:.0f} Hz[/cyan]")

    n_target = int(seconds * info.sampling_rate_hz)
    n_seen = 0
    b.start()
    try:
        for _ in b.samples():
            n_seen += 1
            if n_seen >= n_target:
                break
    finally:
        b.stop()
    console.print(f"  collected [green]{n_seen}[/green] samples in ~{seconds:.1f}s")


@main.command(name="list-models")
@click.option("--registry", type=click.Path(exists=True, file_okay=False), required=True)
@click.option("--subject", default=None, help="filter by subject id")
def list_models(registry: str, subject: str | None) -> None:
    """List models in a registry, optionally filtered by subject."""
    from neurex.registry.registry import ModelRegistry

    reg = ModelRegistry(registry)
    models = reg.list_models(subject_id=subject)
    if not models:
        console.print("[yellow]no models found[/yellow]")
        return

    table = Table(title="Registered models")
    table.add_column("subject", style="cyan")
    table.add_column("paradigm")
    table.add_column("decoder")
    table.add_column("trials")
    table.add_column("fitted_at", style="green")
    for m in models:
        table.add_row(
            m.subject_id,
            m.paradigm,
            m.decoder_class.split(".")[-1],
            str(m.n_training_trials),
            m.fitted_at,
        )
    console.print(table)


@main.command()
@click.argument("session_dir", type=click.Path(exists=True, file_okay=False))
def inspect(session_dir: str) -> None:
    """Print summary of a calibration session directory."""
    from neurex.calibration.session import CalibrationSession

    session = CalibrationSession.load(session_dir)
    console.print(f"[bold]session:[/bold] {session.metadata.session_id}")
    console.print(f"  subject:    {session.metadata.subject_id}")
    console.print(f"  paradigm:   {session.metadata.paradigm}")
    console.print(f"  board:      {session.metadata.board_name}")
    console.print(f"  rate:       {session.metadata.sampling_rate_hz} Hz")
    console.print(f"  channels:   {len(session.metadata.channel_names)}")
    console.print(f"  trials:     {len(session.trials)}")
    console.print(f"  labels:     {dict(session.label_counts())}")
    if session.metadata.notes:
        console.print(f"  notes:      {session.metadata.notes}")


if __name__ == "__main__":
    main()
