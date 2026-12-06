"""Freeze and render image-disjoint chess positions from the pinned Lichess shard."""

import argparse
import hashlib
import io
import json
import random
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

from competition.muse_chess.boards import PROMPT

DATASET = "Lichess/chess-puzzles"
DATA_REVISION = "461725966ea46898ec6481372a6326de3281bfbd"
DATA_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{DATA_REVISION}"
SHARD_NAME = "train-00000-of-00003.parquet"
SHARD_SHA256 = "5352e3bff4d6163851c07a0cc922b1ff72875cc6f75d994bdfc3272a37ca9e87"
ART_REVISION = "63d3e5025b18497003f2590959d7f00e48ebbd89"
ART_URL = f"https://raw.githubusercontent.com/lichess-org/lila/{ART_REVISION}"
MONGE_LICENSE = "Maurizio-Monge-MIT.txt"
CREDITS = {
    "chessnut": ("Alexis Luengas", "https://github.com/LexLuengas", "Apache-2.0", "Chessnut-Apache-2.0.txt"),
    "rhosgfx": ("RhosGFX", "https://rhosgfx.itch.io/", "CC0-1.0", "CC0-1.0.txt"),
    "celtic": ("Maurizio Monge", "https://github.com/maurimo/chess-art", "MIT", MONGE_LICENSE),
    "fantasy": ("Maurizio Monge", "https://github.com/maurimo/chess-art", "MIT", MONGE_LICENSE),
}
NOTICES = {
    "Lichess-README.md": (
        f"{DATA_URL}/README.md",
        "080193c64118ba9e01ebe04dc96797d595ec57994fd8bb04629e123a498b8eed",
    ),
    "Lila-COPYING.md": (f"{ART_URL}/COPYING.md", "7f859c4ebb2a12d701110c5d0eb5f150881938bf16e0c8132863cbd5c27bd92d"),
    "CC0-1.0.txt": (
        "https://creativecommons.org/publicdomain/zero/1.0/legalcode.txt",
        "a2010f343487d3f7618affe54f789f5487602331c0a8d03f49e9a7c547cf0499",
    ),
    "Chessnut-Apache-2.0.txt": (
        "https://raw.githubusercontent.com/LexLuengas/chessnut-pieces/2b8eaf14a31edad7e9deb53b1473e1d4857868a9/LICENSE.txt",
        "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    ),
    MONGE_LICENSE: (
        "https://raw.githubusercontent.com/maurimo/chess-art/18baed27e8a2a721f1d60e7e27452166b3e20c1b/LICENSE",
        "6a659f43b1e9e0000a3b85655ed94d3e70b4de878b3054c5bcc79ff99bc7f253",
    ),
}
STYLE_COUNTS = {
    "train": {"chessnut": 512, "rhosgfx": 512},
    "dev": {"chessnut": 16, "rhosgfx": 16, "celtic": 32},
    "test": {"chessnut": 32, "rhosgfx": 32, "fantasy": 64},
}
POSITION_SEEDS = {"train": 408151, "dev": 726157, "test": 922163}
STYLE_SEEDS = {"train": 355109, "dev": 580031, "test": 791119}
PALETTES = {
    "train": (("#f3deb3", "#ad7758"), ("#dce8ee", "#7895a7")),
    "dev": (("#e7e1d0", "#719084"), ("#f4dec8", "#9d8372")),
    "test": (("#e4eacc", "#83965d"), ("#e9dfec", "#94749e")),
}
ORIENTATIONS = ("white", "black")
SQUARE_SIZE = 72
FRAME_MARGIN = 32
MIN_DISTANCE = 6
PIECES = "KQBNRPkqbnrp"
FAMILIAR = frozenset(("chessnut", "rhosgfx"))


def decode_placement(placement: str) -> np.ndarray:
    """Decode one canonical FEN piece-placement field into 64 ASCII square codes."""
    ranks = placement.split("/")
    if len(ranks) != 8 or any(re.fullmatch(r"[KQBNRPkqbnrp1-8]+", rank) is None for rank in ranks):
        raise ValueError(f"Malformed FEN piece placement {placement!r}.")
    expanded = [re.sub(r"[1-8]", lambda number: "." * int(number.group()), rank) for rank in ranks]
    if any(len(rank) != 8 for rank in expanded) or placement.count("K") != 1 or placement.count("k") != 1:
        raise ValueError(f"Malformed FEN board {placement!r}.")
    return np.frombuffer("".join(expanded).encode("ascii"), dtype=np.uint8)


def board_for_orientation(board: np.ndarray, orientation: str) -> tuple[np.ndarray, str, str]:
    """Return display order and labels without changing the canonical placement."""
    if orientation == "white":
        return board, "abcdefgh", "87654321"
    if orientation == "black":
        return board[::-1], "hgfedcba", "12345678"
    raise ValueError(f"Unknown board orientation {orientation!r}.")


def nearest_position(board: np.ndarray, selected: np.ndarray) -> int:
    """Find the nearest square distance after allowing a 180-degree display rotation."""
    if not len(selected):
        return 64
    same_orientation = np.count_nonzero(selected != board, axis=1).min()
    opposite_orientation = np.count_nonzero(selected != board[::-1], axis=1).min()
    return int(min(same_orientation, opposite_orientation))


def _download(url: str) -> bytes:
    return subprocess.check_output(["curl", "-fsSL", "--retry", "2", "--max-time", "30", url])


def _verify_notices(notices: dict[str, bytes]) -> None:
    for name, text in notices.items():
        if hashlib.sha256(text).hexdigest() != NOTICES[name][1]:
            raise ValueError(f"License notice {name} differs from its verified text.")
    copying = notices["Lila-COPYING.md"].decode("utf-8")
    expected = {"Apache-2.0": "[Apache 2.0]", "CC0-1.0": "[CC0 1.0]", "MIT": "[MIT]"}
    for theme, (artist, _, license_id, _) in CREDITS.items():
        entry = next(line for line in copying.splitlines() if line.startswith(f"public/piece/{theme} |"))
        if artist not in entry or expected[license_id] not in entry:
            raise ValueError(f"Lila's license mapping does not match the expected credit for {theme}.")
    if "license: cc0-1.0" not in notices["Lichess-README.md"].decode("utf-8"):
        raise ValueError("The pinned Lichess dataset card does not declare CC0.")


def _load_assets() -> tuple[dict, dict, dict]:
    try:
        from resvg_py import svg_to_bytes  # noqa: PLC0415
    except ModuleNotFoundError as exc:
        if exc.name != "resvg_py":
            raise
        raise ModuleNotFoundError(
            "Rendering chess sprites requires resvg-py. Install it to run prepare.", name=exc.name
        ) from exc

    assets = {
        (theme, piece): f"public/piece/{theme}/{'w' if piece.isupper() else 'b'}{piece.upper()}.svg"
        for theme in CREDITS
        for piece in PIECES
    }
    with ThreadPoolExecutor(max_workers=12) as executor:
        notices = dict(zip(NOTICES, executor.map(_download, [source[0] for source in NOTICES.values()]), strict=True))
        svgs = dict(
            zip(assets, executor.map(_download, [f"{ART_URL}/{path}" for path in assets.values()]), strict=True)
        )
    _verify_notices(notices)
    sprites, asset_hashes = {}, {}
    for key, svg in svgs.items():
        data = svg_to_bytes(
            svg_string=svg.decode("utf-8"), width=SQUARE_SIZE, height=SQUARE_SIZE, skip_system_fonts=True
        )
        with Image.open(io.BytesIO(data)) as frame:
            sprite = frame.convert("RGBA")
        if sprite.getchannel("A").getbbox() is None or sprite.size != (SQUARE_SIZE, SQUARE_SIZE):
            raise ValueError(f"Unexpected rasterization of {assets[key]}.")
        sprites[key] = sprite
        asset_hashes[assets[key]] = hashlib.sha256(svg).hexdigest()
    return sprites, notices, asset_hashes


def _style_assignments(split: str) -> list[tuple[str, str, int]]:
    assignments = [
        (theme, orientation, palette)
        for theme, count in STYLE_COUNTS[split].items()
        for orientation in ORIENTATIONS
        for palette in range(len(PALETTES[split]))
        for _ in range(count // (len(ORIENTATIONS) * len(PALETTES[split])))
    ]
    random.Random(STYLE_SEEDS[split]).shuffle(assignments)
    return assignments


def _select_positions(shard: Path) -> tuple[dict, dict]:
    with shard.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHARD_SHA256:
            raise ValueError("The local chess puzzle Parquet does not match the pinned Hub shard.")
    table = pq.read_table(shard, columns=["PuzzleId", "GameId", "FEN"])
    selected = np.empty((sum(sum(counts.values()) for counts in STYLE_COUNTS.values()), 64), dtype=np.uint8)
    splits, rejected, games = {}, {}, set()
    total = 0
    for split in ("test", "dev", "train"):
        assignments = _style_assignments(split)
        rng = random.Random(POSITION_SEEDS[split])
        offsets = rng.sample(range(len(table)), len(assignments) * 3)
        rows, rejected[split] = [], Counter()
        for puzzle in table.take(offsets).to_pylist():
            if puzzle["GameId"] in games:
                rejected[split]["repeated_game"] += 1
                continue
            placement = puzzle["FEN"].split()[0]
            board = decode_placement(placement)
            if (distance := nearest_position(board, selected[:total])) < MIN_DISTANCE:
                rejected[split]["exact_or_rotated_duplicate" if distance == 0 else "near_duplicate"] += 1
                continue
            selected[total] = board
            total += 1
            games.add(puzzle["GameId"])
            rows.append((puzzle["PuzzleId"], puzzle["GameId"], placement, board, *assignments[len(rows)]))
            if len(rows) == len(assignments):
                break
        if len(rows) != len(assignments):
            raise ValueError(f"Insufficient distinct positions to fill the {split} split.")
        splits[split] = rows
    return splits, {"shard_rows": len(table), "rejected": rejected}


def _render_board(board: np.ndarray, orientation: str, palette: tuple[str, str], sprites: dict) -> Image.Image:
    display, files, ranks = board_for_orientation(board, orientation)
    board_span = 8 * SQUARE_SIZE
    size = (board_span + 2 * FRAME_MARGIN,) * 2
    image = Image.new("RGB", size, "#242832")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    for index, value in enumerate(display):
        row, column = divmod(index, 8)
        left, top = FRAME_MARGIN + column * SQUARE_SIZE, FRAME_MARGIN + row * SQUARE_SIZE
        draw.rectangle((left, top, left + SQUARE_SIZE - 1, top + SQUARE_SIZE - 1), fill=palette[(row + column) % 2])
        if (piece := chr(value)) != ".":
            sprite = sprites[piece]
            image.paste(sprite, (left, top), sprite)
    for index, (file, rank) in enumerate(zip(files, ranks, strict=True)):
        center = FRAME_MARGIN + index * SQUARE_SIZE + SQUARE_SIZE // 2
        for gutter in (FRAME_MARGIN // 2, board_span + 3 * FRAME_MARGIN // 2):
            draw.text((center, gutter), file, fill="#f5f3ed", font=font, anchor="mm")
            draw.text((gutter, center), rank, fill="#f5f3ed", font=font, anchor="mm")
    return image


def _split_distance(first: list[tuple], second: list[tuple]) -> int:
    reference = np.array([row[3] for row in second])
    return min(nearest_position(row[3], reference) for row in first)


def _write_split(output: Path, split: str, cases: list[tuple], sprites: dict) -> dict:
    images = output / "images" / split
    images.mkdir(parents=True)
    rows, colors, source_games = [], {}, {}
    for puzzle_id, game_id, placement, board, theme, orientation, palette_index in cases:
        image_path = images / f"{puzzle_id}.png"
        palette = PALETTES[split][palette_index]
        picture = _render_board(board, orientation, palette, {piece: sprites[theme, piece] for piece in PIECES})
        picture.save(image_path, compress_level=6)
        colors[puzzle_id] = palette_index
        source_games[puzzle_id] = game_id
        rows.append(
            {
                "id": puzzle_id,
                "image": image_path.relative_to(output).as_posix(),
                "image_sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                "piece_placement": placement,
                "orientation": orientation,
                "theme": theme,
                "group": "familiar" if theme in FAMILIAR else "unseen_style",
                "split": split,
            }
        )
    data = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode("utf-8")
    (output / f"{split}.jsonl").write_bytes(data)
    summary = {
        "rows": len(rows),
        "sha256": hashlib.sha256(data).hexdigest(),
        "themes": dict(sorted(Counter(row["theme"] for row in rows).items())),
        "groups": dict(sorted(Counter(row["group"] for row in rows).items())),
        "orientations": dict(sorted(Counter(row["orientation"] for row in rows).items())),
    }
    summary["palette_indices_by_id"] = colors
    summary["source_game_ids"] = source_games
    return summary


def prepare(shard: Path, output: Path) -> dict:
    """Write the split manifests and one attributed board rendering per selected puzzle."""
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite the frozen dataset at {output}.")
    sprites, notices, assets = _load_assets()
    splits, selection = _select_positions(shard)
    distance = {
        f"{left}/{right}": _split_distance(splits[left], splits[right])
        for left, right in (("train", "dev"), ("train", "test"), ("dev", "test"))
    }
    if min(distance.values()) < MIN_DISTANCE:
        raise ValueError("Selected splits contain overlapping or near-duplicate boards.")
    output.mkdir(parents=True)
    license_directory = output / "licenses"
    license_directory.mkdir()
    for name, text in notices.items():
        (license_directory / name).write_bytes(text)
    for split, cases in splits.items():
        selection[split] = _write_split(output, split, cases, sprites)

    counts = {split: selection[split] for split in STYLE_COUNTS}
    audit = {
        "position_source": {
            "dataset": DATASET,
            "revision": DATA_REVISION,
            "shard_url": f"{DATA_URL}/data/{SHARD_NAME}",
            "shard_sha256": SHARD_SHA256,
            "shard_rows": selection["shard_rows"],
            "license": "CC0-1.0",
            "license_path": "licenses/CC0-1.0.txt",
            "fen_field": "Stored Lichess FEN, first field only. No solution move applied.",
        },
        "artwork": {
            "commit": ART_REVISION,
            "source_url": ART_URL,
            "svg_sha256": assets,
            "credits": {
                theme: {
                    "artist": artist,
                    "artist_url": artist_url,
                    "license": license_id,
                    "license_url": NOTICES[license_file][0],
                    "license_path": f"licenses/{license_file}",
                }
                for theme, (artist, artist_url, license_id, license_file) in CREDITS.items()
            },
            "notice_sha256": {name: {"url": url, "sha256": digest} for name, (url, digest) in NOTICES.items()},
        },
        "recipe": {
            "prompt": PROMPT,
            "position_seeds": POSITION_SEEDS,
            "style_seeds": STYLE_SEEDS,
            "palette_colors_light_dark": PALETTES,
            "square_pixels": SQUARE_SIZE,
            "frame_pixels": FRAME_MARGIN,
            "dependencies": {name: version(name) for name in ("numpy", "Pillow", "pyarrow", "resvg-py")},
        },
        "filters": {
            "minimum_distance": MIN_DISTANCE,
            "distance_definition": "Minimum of canonical square Hamming distance and distance after 180-degree rotation",
            "observed_minimum_cross_split_distance": distance,
            "rejected_candidates": selection["rejected"],
            "max_positions_per_source_game": 1,
        },
        "splits": counts,
    }
    (output / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    return audit


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, required=True, help="Local copy of the pinned Parquet shard.")
    parser.add_argument("--output", type=Path, required=True, help="Path to a new output directory.")
    args = parser.parse_args()
    audit = prepare(args.shard, args.output)
    counts = {split: data["rows"] for split, data in audit["splits"].items()}
    sys.stdout.write(json.dumps(counts, indent=2) + "\n")
