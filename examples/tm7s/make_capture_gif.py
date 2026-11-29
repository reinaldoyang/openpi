#!/usr/bin/env python3
"""Combine rollout start frames into one GIF for comparing initial states.

Each frame shows one trial's table and wrist images side by side, labelled with
its timestamp and trial number. Trials play in chronological order.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image
from PIL import ImageDraw
from PIL import ImageFont

LABEL_HEIGHT = 28


def load_pairs(capture_dir: Path) -> list[tuple[str, Path, Path]]:
    pairs = []
    for table in sorted(capture_dir.glob("*_table.png")):
        stamp = table.name.removesuffix("_table.png")
        wrist = capture_dir / f"{stamp}_wrist.png"
        if wrist.is_file():
            pairs.append((stamp, table, wrist))
    return pairs


def make_frame(
    stamp: str, index: int, total: int, table: Path, wrist: Path | None, scale: float, note: str = ""
) -> Image.Image:
    """Table | wrist side by side, or the table camera alone when ``wrist`` is None."""
    images = [Image.open(path).convert("RGB") for path in (table, wrist) if path is not None]
    width, height = (round(value * scale) for value in images[0].size)
    images = [image.resize((width, height)) for image in images]
    frame = Image.new("RGB", (width * len(images), height + LABEL_HEIGHT), (28, 31, 38))
    for i, image in enumerate(images):
        frame.paste(image, (width * i, LABEL_HEIGHT))
    draw = ImageDraw.Draw(frame)
    font = ImageFont.load_default(size=18)
    if wrist is None:
        draw.text((8, 4), f"trial {index}/{total}{'   ' + note if note else ''}   {stamp}", fill=(235, 238, 245), font=font)
        return frame
    draw.text((8, 4), f"TABLE   trial {index}/{total}{'   ' + note if note else ''}", fill=(235, 238, 245), font=font)
    draw.text((width + 8, 4), f"WRIST   {stamp}", fill=(235, 238, 245), font=font)
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, default=Path("rollout_captures"))
    parser.add_argument("--output", type=Path, default=None, help="default: <capture-dir>/initial_states.gif")
    parser.add_argument("--seconds-per-trial", type=float, default=1.0)
    parser.add_argument("--scale", type=float, default=0.5, help="resize factor for each camera image")
    args = parser.parse_args()

    pairs = load_pairs(args.capture_dir)
    if not pairs:
        print(f"No table/wrist pairs found in {args.capture_dir}")
        return 1
    frames = [
        make_frame(stamp, index, len(pairs), table, wrist, args.scale)
        for index, (stamp, table, wrist) in enumerate(pairs, start=1)
    ]
    output = args.output or args.capture_dir / "initial_states.gif"
    frames[0].save(
        output,
        save_all=True,
        append_images=frames[1:],
        duration=round(args.seconds_per_trial * 1000),
        loop=0,
    )
    print(f"Wrote {len(frames)} trials to {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
