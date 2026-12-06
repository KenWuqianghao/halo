"""Read frozen board manifests and their verified image bytes."""

import json
from hashlib import sha256
from pathlib import Path

PROMPT = (
    "Transcribe the chessboard as the piece-placement field of FEN. Use ranks 8 through 1 and files a through h "
    "regardless of the board orientation. Use uppercase letters for White, lowercase letters for Black, digits for "
    "consecutive empty squares, and / between ranks. Output only the piece-placement field."
)


def load_manifest(path: Path, split: str) -> list[dict]:
    """Require a nonempty declared split and distinct case IDs."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path} must contain a nonempty set of distinct case IDs.")
    if any(row["split"] != split for row in rows):
        raise ValueError(f"{path} must contain only the {split} split.")
    return rows


def board_image_bytes(root: Path, row: dict) -> bytes:
    """Read the image under the data root and check its recorded digest."""
    path = (root / row["image"]).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f"Image for {row['id']} leaves the data root.")
    data = path.read_bytes()
    if sha256(data).hexdigest() != row["image_sha256"]:
        raise ValueError(f"Image for {row['id']} differs from its frozen digest.")
    return data
