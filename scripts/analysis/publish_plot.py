"""Publish a rendered comparison to the local results/plots gallery."""
import argparse
from fcntl import flock, LOCK_EX
from pathlib import Path
import re
from shutil import copyfile


GALLERY = Path(__file__).resolve().parents[2] / "results" / "plots"


def add_link(index, title, heading, label, png, svg):
    content = index.read_text() if index.exists() else f"# {title}\n"
    lines = content.splitlines()
    entry = f"- [{label}]({png})"
    if svg:
        entry += f" · [SVG]({svg})"
    existing = next((i for i, line in enumerate(lines) if f"]({png})" in line), None)
    if existing is not None:
        lines[existing] = entry
    elif f"## {heading}" in lines:
        lines.insert(lines.index(f"## {heading}") + 1, "\n" + entry)
    else:
        lines.extend(["", f"## {heading}", "", entry])
    index.write_text("\n".join(lines) + "\n")


def publish(png, svg, environment, task, comparison, label, snapshot=None, gallery=GALLERY):
    """Stable filenames omit run budget and seed count. Named snapshots are immutable."""
    gallery.mkdir(parents=True, exist_ok=True)
    with (gallery / ".publish.lock").open("a") as lock:
        flock(lock, LOCK_EX)
        return _publish(png, svg, environment, task, comparison, label, snapshot, gallery)


def _publish(png, svg, environment, task, comparison, label, snapshot, gallery):
    for part in (environment, task, comparison, snapshot):
        if part is not None and not re.fullmatch(r"[\w.-]+", part):
            raise ValueError(f"Use a filename component without spaces or slashes: {part!r}")
        if part in (".", ".."):
            raise ValueError("Expected a name, not a directory reference")
    sources = [Path(png)] + ([Path(svg)] if svg else [])
    for source, suffix in zip(sources, (".png", ".svg")):
        if source.suffix != suffix or not source.is_file():
            raise ValueError(f"Expected a rendered {suffix} file: {source}")
    stem = f"{task}-{comparison}"
    current = gallery / environment
    archive = gallery / "archive"
    if snapshot:
        for source in sources:
            dest = archive / f"{stem}-{snapshot}{source.suffix}"
            if dest.exists() and dest.read_bytes() != source.read_bytes():
                raise ValueError(f"Snapshot already exists with different contents: {dest}")
        archive.mkdir(parents=True, exist_ok=True)
        for source in sources:
            dest = archive / f"{stem}-{snapshot}{source.suffix}"
            if not dest.exists():
                copyfile(source, dest)
        add_link(archive / "index.md", "Pilots and earlier seed subsets", environment,
                 f"{label} ({snapshot})", f"{stem}-{snapshot}.png",
                 f"{stem}-{snapshot}.svg" if svg else None)
    current.mkdir(parents=True, exist_ok=True)
    for source in sources:
        dest = current / f"{stem}{source.suffix}"
        if source.resolve() != dest.resolve():
            copyfile(source, dest)
    add_link(gallery / "index.md", "Experiment plots", environment, label,
             f"{environment}/{stem}.png", f"{environment}/{stem}.svg" if svg else None)
    if snapshot:
        index = gallery / "index.md"
        content = index.read_text()
        if "](archive/index.md)" not in content:
            index.write_text(content + "\n[Pilots and earlier seed subsets](archive/index.md)\n")
    return current / f"{stem}.png"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("png", type=Path)
    parser.add_argument("--svg", type=Path)
    for field in ("environment", "task", "comparison", "label"):
        parser.add_argument(f"--{field}", required=True)
    parser.add_argument("--snapshot", help="Also archive this named pilot or seed subset")
    print(publish(**vars(parser.parse_args())))
