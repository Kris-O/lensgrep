"""lensgrep CLI - Typer commands."""

from __future__ import annotations

import contextlib
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from . import __version__
from .core.cluster import cluster_all
from .core.db import Database
from .core.embedder import Embedder
from .core.paths import data_dir, db_path
from .core.refine import RefineResult, SimilarityBin, plan_refine
from .core.scanner import Scanner

# Force UTF-8 stdout/stderr — Windows legacy code pages (cp1250 etc.) choke on
# common output chars otherwise. No-op on POSIX.
for _stream in (sys.stdout, sys.stderr):
    reconfigure = getattr(_stream, "reconfigure", None)
    if reconfigure is not None:
        with contextlib.suppress(OSError, ValueError):
            reconfigure(encoding="utf-8", errors="replace")

app = typer.Typer(
    name="lensgrep",
    help="Grep for your photo library. Find any person across thousands of photos, locally.",
    no_args_is_help=True,
    context_settings={"help_option_names": ["-h", "--help"]},
)
console = Console()


def _version_cb(value: bool) -> None:
    if value:
        console.print(f"lensgrep {__version__}")
        raise typer.Exit()


def _render_similarity_histogram(histogram: list[SimilarityBin]) -> Table:
    table = Table(title="Similarity to anchor", show_lines=False)
    table.add_column("bin", style="cyan")
    table.add_column("count", justify="right")
    table.add_column("bar", style="green")

    max_count = max((bucket.count for bucket in histogram), default=0)
    for bucket in histogram:
        width = 0 if max_count == 0 else max(1, round((bucket.count / max_count) * 24))
        bar = "#" * width if bucket.count else ""
        table.add_row(bucket.label, str(bucket.count), bar)
    return table


def _print_refine_plan(person_name: str, threshold: float, result: RefineResult) -> None:
    console.print(
        f"[cyan]anchor[/] face_id={result.anchor_face_id}  threshold={threshold:.2f}  "
        f"person={person_name}"
    )
    console.print(_render_similarity_histogram(result.histogram))


@app.callback()
def _root(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version", callback=_version_cb, is_eager=True, help="Print version and exit."
        ),
    ] = None,
) -> None:
    pass


@app.command()
def scan(
    paths: Annotated[list[Path], typer.Argument(help="Folders or files to scan (recursive).")],
    incremental: Annotated[
        bool,
        typer.Option("--incremental/--full", help="Skip already-scanned files based on mtime."),
    ] = True,
    gpu: Annotated[bool, typer.Option("--gpu/--cpu", help="Use CUDA if available.")] = True,
    max_side: Annotated[
        int, typer.Option(help="Downscale images longer than this for detection.")
    ] = 2400,
    recluster: Annotated[
        bool, typer.Option("--recluster/--no-recluster", help="Re-run DBSCAN after scan.")
    ] = True,
) -> None:
    """Scan folders for faces and store embeddings in the local database."""
    db = Database()
    embedder = Embedder(gpu=gpu)
    scanner = Scanner(db, embedder, max_side=max_side)

    console.print(f"[cyan]>>[/] scanning {len(paths)} root(s) -> {db_path()}")
    stats = scanner.scan(paths, incremental=incremental)
    console.print(
        f"[green]done[/]  scanned={stats.scanned}  skipped={stats.skipped}  "
        f"new={stats.new_or_changed}  faces+={stats.faces_added}  fail={stats.failures}"
    )

    if recluster and stats.faces_added > 0:
        console.print("[cyan]>>[/] re-clustering...")
        counts = cluster_all(db)
        n_clusters = sum(1 for k in counts if k >= 0)
        n_noise = counts.get(-1, 0)
        console.print(f"[green]clustered[/] {n_clusters} groups, {n_noise} unassigned")

    db.close()


@app.command()
def people(
    min_size: Annotated[int, typer.Option(help="Minimum cluster size to show.")] = 5,
    limit: Annotated[int, typer.Option(help="Max rows to display.")] = 50,
) -> None:
    """List detected clusters of faces - name them with `lensgrep name`."""
    db = Database()
    clusters = db.cluster_summary(min_size=min_size)[:limit]
    persons = {p.id: p for p in db.list_persons()}

    table = Table(title="People (clusters)")
    table.add_column("Cluster", justify="right", style="cyan")
    table.add_column("Faces", justify="right")
    table.add_column("Named as", style="green")
    for cid, n, pid, _pname in clusters:
        name = persons[pid].name if pid in persons else "-"
        table.add_row(str(cid), str(n), name)
    console.print(table)

    named_table = Table(title="\nNamed persons")
    named_table.add_column("Name", style="green")
    named_table.add_column("Faces", justify="right")
    named_table.add_column("Note", style="dim")
    for p in db.list_persons():
        named_table.add_row(p.name, str(p.face_count), p.note or "")
    console.print(named_table)

    db.close()


@app.command()
def name(
    cluster_id: Annotated[int, typer.Argument(help="Cluster id from `lensgrep people`.")],
    person_name: Annotated[str, typer.Argument(help="Name to assign.")],
    note: Annotated[str | None, typer.Option(help="Optional note.")] = None,
) -> None:
    """Tag a cluster of faces with a person's name."""
    db = Database()
    with db.tx():
        pid = db.upsert_person(person_name, note)
        n = db.assign_person_to_cluster(cluster_id, pid)
    console.print(f"[green]ok[/] '{person_name}' <- cluster {cluster_id}, assigned {n} face(s)")
    db.close()


@app.command()
def find(
    person_name: Annotated[str, typer.Argument(help="Person name to find photos of.")],
    limit: Annotated[int, typer.Option("-n", "--limit", help="Max photos to list.")] = 50,
    paths_only: Annotated[
        bool, typer.Option("--paths", help="Print file paths only (one per line).")
    ] = False,
) -> None:
    """Find photos of a tagged person."""
    db = Database()
    person = db.get_person(person_name)
    if person is None:
        console.print(f"[red]error[/] no such person: {person_name}")
        raise typer.Exit(1)
    rows = db.find_images_for_person(person.id, limit=limit)
    seen: set[str] = set()
    rows = [r for r in rows if not (r[1] in seen or seen.add(r[1]))]

    if paths_only:
        for _fid, p, _d, _s in rows:
            console.print(p, highlight=False, markup=False)
    else:
        table = Table(title=f"Photos of {person.name}  ({len(rows)} shown)")
        table.add_column("#", justify="right")
        table.add_column("path")
        table.add_column("det", justify="right")
        table.add_column("sharp", justify="right")
        for i, (_fid, p, d, s) in enumerate(rows, 1):
            table.add_row(str(i), p, f"{d:.2f}", f"{s:.0f}")
        console.print(table)

    db.close()


@app.command()
def refine(
    person_name: Annotated[str, typer.Argument(help="Person name to refine.")],
    threshold: Annotated[
        float, typer.Option(help="Drop tagged faces below this anchor similarity.")
    ] = 0.55,
    apply: Annotated[
        bool, typer.Option("--apply", help="Actually untag the dropped faces.")
    ] = False,
) -> None:
    """Untag faces that do not look like the named person."""
    db = Database()
    person = db.get_person(person_name)
    if person is None:
        db.close()
        console.print(f"[red]error[/] no such person: {person_name}")
        raise typer.Exit(1)

    faces = db.faces_for_person(person.id)
    if not faces:
        db.close()
        console.print(f"[red]error[/] no tagged faces for person: {person_name}")
        raise typer.Exit(1)

    result = plan_refine(faces, threshold=threshold)
    _print_refine_plan(person.name, threshold, result)

    if not apply:
        console.print(f"[yellow]would keep {result.kept}, drop {result.dropped} face(s).[/]")
        console.print("\n[dim]Read-only listing. Re-run with [bold]--apply[/bold] to act.[/]")
        db.close()
        return

    updated = db.untag_faces(result.dropped_face_ids)
    console.print(f"[green]ok[/] kept {result.kept}, dropped {updated} face(s)")
    db.close()


@app.command()
def export(
    person_name: Annotated[str, typer.Argument(help="Person to export.")],
    out_dir: Annotated[Path, typer.Argument(help="Destination folder.")],
    limit: Annotated[int, typer.Option("-n", "--limit", help="Max photos.")] = 1000,
    mode: Annotated[str, typer.Option(help="copy | symlink | hardlink")] = "copy",
) -> None:
    """Copy/symlink all photos of a person into a folder."""
    from .exporters.files import export_person_files

    db = Database()
    n = export_person_files(db, person_name, out_dir, limit=limit, mode=mode)
    console.print(f"[green]ok[/] exported {n} photo(s) to {out_dir}")
    db.close()


@app.command()
def lora(
    person_name: Annotated[str, typer.Argument(help="Person to build LoRA dataset for.")],
    out_dir: Annotated[Path, typer.Argument(help="Destination folder for the dataset.")],
    size: Annotated[
        int, typer.Option("-n", "--size", help="Target dataset size (35-60 recommended).")
    ] = 50,
    resolution: Annotated[int, typer.Option(help="Crop resolution (1024 for SDXL/Flux).")] = 1024,
    token: Annotated[
        str | None, typer.Option(help="Caption token. Defaults to lowercased person name.")
    ] = None,
    captions: Annotated[str, typer.Option(help="template | none")] = "template",
) -> None:
    """Build a Flux/SDXL LoRA training dataset for a tagged person."""
    from .exporters.lora import build_lora_dataset

    db = Database()
    n = build_lora_dataset(
        db,
        person_name,
        out_dir,
        size=size,
        resolution=resolution,
        token=token,
        captions=captions,
    )
    console.print(
        f"[green]ok[/] LoRA dataset: {n} image(s) at {resolution}x{resolution} -> {out_dir}"
    )
    console.print(f"  Token: [cyan]{token or person_name.lower().replace(' ', '_')}[/]")
    console.print("  Next: open AI Toolkit / kohya_ss -> point dataset path here -> train.")
    db.close()


@app.command()
def stats() -> None:
    """Show database statistics."""
    db = Database()
    s = db.stats()
    table = Table(title=f"lensgrep - {data_dir()}")
    table.add_column("metric", style="cyan")
    table.add_column("value", justify="right")
    for k, v in s.items():
        table.add_row(k.replace("_", " "), f"{v:,}")
    console.print(table)
    db.close()


@app.command()
def dupes(
    near: Annotated[
        bool,
        typer.Option(
            "--near/--exact", help="Find perceptually-similar duplicates (default: --exact only)."
        ),
    ] = False,
    threshold: Annotated[
        int,
        typer.Option(
            help="pHash Hamming distance for --near (0=identical, 5=common dupes, 10=loose)."
        ),
    ] = 5,
    keep: Annotated[
        str,
        typer.Option(
            help="Which file to keep per group: largest | oldest | newest | shortest-path"
        ),
    ] = "largest",
    mode: Annotated[
        str, typer.Option(help="What to do with victims: list | delete | symlink")
    ] = "list",
    limit: Annotated[int, typer.Option("-n", "--limit", help="Max groups to display.")] = 50,
) -> None:
    """Find duplicate photos in the indexed library.

    By default, --exact (bit-identical files) and --mode list (read-only).
    Run `lensgrep dupes --mode delete` to actually free disk space.
    """
    from .core.dedupe import (
        execute_actions,
        find_exact_duplicates,
        find_near_duplicates,
        plan_actions,
    )

    db = Database()
    if near:
        console.print(f"[cyan]>>[/] finding near-duplicates (pHash distance <= {threshold})...")
        groups = find_near_duplicates(db, threshold=threshold)
        actions_threshold: int | None = threshold
    else:
        console.print("[cyan]>>[/] finding exact duplicates (SHA-256 match)...")
        groups = find_exact_duplicates(db)
        actions_threshold = None

    if not groups:
        console.print("[green]No duplicates found.[/]")
        db.close()
        return

    actions = plan_actions(groups, strategy=keep, max_keeper_distance=actions_threshold)
    total_freeable = sum(a.bytes_freed for a in actions)

    console.print(
        f"[yellow]Found {len(groups)} group(s), {sum(len(a.victims) for a in actions)} extra file(s), "
        f"could free {total_freeable / 1024 / 1024:.1f} MB.[/]"
    )

    for i, act in enumerate(actions[:limit], 1):
        t = Table(title=f"Group {i}  (keep={keep})", show_lines=False)
        t.add_column("role", style="cyan")
        t.add_column("path")
        t.add_column("size", justify="right")
        t.add_column("WxH", justify="right")
        t.add_row(
            "KEEP",
            act.keeper.path,
            f"{act.keeper.size / 1024:.0f} KB",
            f"{act.keeper.width}x{act.keeper.height}" if act.keeper.width else "?",
        )
        for v in act.victims:
            t.add_row(
                f"[red]{mode}[/]",
                v.path,
                f"{v.size / 1024:.0f} KB",
                f"{v.width}x{v.height}" if v.width else "?",
            )
        console.print(t)

    if mode == "list":
        console.print(
            "\n[dim]Read-only listing. Re-run with [bold]--mode delete[/bold] or [bold]--mode symlink[/bold] to act.[/]"
        )
    else:
        removed, freed = execute_actions(db, actions, mode=mode)
        console.print(f"[green]ok[/] {mode}d {removed} file(s), freed {freed / 1024 / 1024:.1f} MB")

    db.close()


@app.command()
def recluster(
    eps: Annotated[float, typer.Option(help="DBSCAN epsilon (cosine distance).")] = 0.35,
    min_samples: Annotated[int, typer.Option(help="DBSCAN min samples.")] = 5,
) -> None:
    """Re-cluster all face embeddings."""
    db = Database()
    console.print(f"[cyan]>>[/] re-clustering (eps={eps}, min_samples={min_samples})...")
    counts = cluster_all(db, eps=eps, min_samples=min_samples)
    n_clusters = sum(1 for k in counts if k >= 0)
    n_noise = counts.get(-1, 0)
    console.print(f"[green]done[/] {n_clusters} clusters, {n_noise} noise")
    db.close()


if __name__ == "__main__":
    app()
