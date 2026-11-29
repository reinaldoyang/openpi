#!/usr/bin/env python3
"""Local web viewer for TM7S rollout episodes (localhost only, nothing deployed).

Reads what rollout.py writes:
  rollout_logs/episodes.csv            one row per tagged episode (Up/Down keys)
  rollout_logs/<time>_feedback.csv     every TMRTS reading (joints, TCP, torque, force)
  rollout_logs/<time>_sends.csv        every 50 Hz S/J send (live runs)
  rollout_captures/<time>_{table,wrist}.png   frames saved at each S press

Runs recorded before episodes.csv existed are split into episodes by the sends
log's generation counter and shown as "no tag".

    uv run examples/tm7s/rollout_viewer.py            # then open http://127.0.0.1:8770
"""

from __future__ import annotations

import argparse
import csv
import io
from datetime import datetime
from datetime import timedelta
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import json
import math
from pathlib import Path
import re
from typing import Any
from urllib.parse import parse_qs
from urllib.parse import urlparse

import make_capture_gif  # sibling script: labelled table|wrist frames
import numpy as np
import pandas as pd

RUN_RE = re.compile(r"^(\d{8}_\d{6})_feedback\.csv$")
CAPTURE_RE = re.compile(r"^(\d{8}_\d{6})_(table|wrist)\.png$")
STAMP_FORMAT = "%Y%m%d_%H%M%S"
MAX_POINTS = 4000
MOVING_DEG_S = 3.0
WINDOW_MARGIN_S = 0.01
JOINTS = range(1, 7)
NO_PROMPT = "(no prompt)"  # episodes recorded before prompts were logged
GIF_SECONDS_PER_TRIAL = 1.0
GIF_SCALE = 0.75  # table camera only: 480x360


def _stamp_time(stamp: str) -> datetime:
    return datetime.strptime(stamp, STAMP_FORMAT)  # noqa: DTZ007 (local wall clock, as rollout.py)


def _finite(value: float) -> float | None:
    return None if value is None or not math.isfinite(value) else round(float(value), 4)


class RolloutData:
    def __init__(self, log_dir: Path, capture_dir: Path) -> None:
        self.log_dir = log_dir
        self.capture_dir = capture_dir

    # --- discovery -------------------------------------------------------
    def runs(self) -> list[str]:
        if not self.log_dir.is_dir():
            return []
        return sorted(m.group(1) for f in self.log_dir.iterdir() if (m := RUN_RE.match(f.name)))

    def captures(self) -> list[str]:
        if not self.capture_dir.is_dir():
            return []
        return sorted({m.group(1) for f in self.capture_dir.iterdir() if (m := CAPTURE_RE.match(f.name))})

    def _frames(self, stamp: str | None) -> dict[str, str]:
        if not stamp:
            return {}
        return {
            view: f"{stamp}_{view}.png"
            for view in ("table", "wrist")
            if (self.capture_dir / f"{stamp}_{view}.png").exists()
        }

    def _tagged(self) -> list[dict[str, str]]:
        path = self.log_dir / "episodes.csv"
        if not path.exists():
            return []
        with path.open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def episodes(self) -> list[dict[str, Any]]:
        runs = self.runs()
        captures = self.captures()
        tagged = self._tagged()
        tagged_runs = set()
        episodes: list[dict[str, Any]] = []
        for index, row in enumerate(tagged):
            run = None
            match = re.search(r"(\d{8}_\d{6})_feedback\.csv", row.get("feedback_log", ""))
            if match and match.group(1) in runs:
                run = match.group(1)
                tagged_runs.add(run)
            frame_stamp = re.search(r"(\d{8}_\d{6})_\*\.png", row.get("start_frames", ""))
            episodes.append(
                {
                    # Stable across deletions: keyed on the recorded start, not the row position.
                    "id": f"tag_{row.get('start_t_s') or index}",
                    "run": run,
                    "row_key": [row.get("start_time", ""), row.get("start_t_s", "")],
                    "t0": float(row["start_t_s"]) if row.get("start_t_s") else None,
                    "t1": float(row["end_t_s"]) if row.get("end_t_s") else None,
                    "start_time": row.get("start_time", ""),
                    "duration_s": float(row["duration_s"]) if row.get("duration_s") else None,
                    "outcome": row.get("outcome", "untagged"),
                    "stop_reason": row.get("stop_reason", ""),
                    "prompt": row.get("prompt", ""),
                    "policy_steps": row.get("policy_steps", ""),
                    "settings": {
                        key: row.get(key, "")
                        for key in (
                            "action_space",
                            "actuation",
                            "overlap_steps",
                            "camera_exposure",
                            "max_joint_speed_deg_s",
                            "max_arm_point_speed_mm_s",
                        )
                    },
                    "frames": self._frames(frame_stamp.group(1) if frame_stamp else None),
                }
            )
        # Older runs without episodes.csv rows: one episode per running generation.
        for run in runs:
            if run in tagged_runs:
                continue
            sends = self.log_dir / f"{run}_sends.csv"
            if not sends.exists():
                continue
            frame = pd.read_csv(sends, usecols=["t_s", "generation", "live", "step"])
            run_start = _stamp_time(run)
            first_t = self._first_feedback_time(run)
            running = [g for g, group in frame.groupby("generation") if group.live.any()]
            for generation in running:
                group = frame[frame.generation == generation]
                t0, t1 = float(group.t_s.min()), float(group.t_s.max())
                start = run_start + timedelta(seconds=t0 - first_t) if first_t is not None else run_start
                episodes.append(
                    {
                        "id": f"{run}_g{generation}",
                        "run": run,
                        "generation": int(generation),
                        "t0": t0,
                        "t1": t1,
                        "start_time": start.strftime("%Y-%m-%d %H:%M:%S"),
                        "duration_s": round(t1 - t0, 1),
                        "outcome": "no tag",
                        "stop_reason": "",
                        "prompt": "",
                        "policy_steps": int(group.step.max() - group.step.min()),
                        "settings": {},
                        "frames": self._frames(self._capture_near(captures, start)),
                    }
                )
        episodes.sort(key=lambda e: e["start_time"], reverse=True)
        return episodes

    # --- initial-state GIFs ------------------------------------------------
    def _starts(self) -> dict[str, list[dict[str, Any]]]:
        """Episodes with a table start frame, oldest first, grouped by prompt (one per S press)."""
        groups: dict[str, dict[str, dict[str, Any]]] = {}
        for e in self.episodes():
            frames = e["frames"]
            if "table" in frames:
                stamp = frames["table"].removesuffix("_table.png")
                groups.setdefault(e["prompt"] or NO_PROMPT, {}).setdefault(stamp, e)
        return {p: [g[s] for s in sorted(g)] for p, g in groups.items()}

    def gif_prompts(self) -> list[dict[str, Any]]:
        return [{"prompt": p, "count": len(e)} for p, e in sorted(self._starts().items(), key=lambda x: -len(x[1]))]

    def initial_state_gif(self, prompt: str) -> bytes:
        episodes = self._starts().get(prompt)
        if not episodes:
            raise FileNotFoundError(prompt)
        frames = [
            make_capture_gif.make_frame(
                e["frames"]["table"].removesuffix("_table.png"),
                index,
                len(episodes),
                self.capture_dir / e["frames"]["table"],
                None,
                GIF_SCALE,
                note=e["outcome"].upper(),
            )
            for index, e in enumerate(episodes, start=1)
        ]
        out = io.BytesIO()
        frames[0].save(
            out, format="GIF", save_all=True, append_images=frames[1:],
            duration=round(GIF_SECONDS_PER_TRIAL * 1000), loop=0,
        )
        return out.getvalue()

    @staticmethod
    def _capture_near(captures: list[str], when: datetime) -> str | None:
        """The start frames saved within 3 s of ``when`` (S saves them just before the episode starts)."""
        best = min(captures, key=lambda c: abs((_stamp_time(c) - when).total_seconds()), default=None)
        if best is None or abs((_stamp_time(best) - when).total_seconds()) > 3.0:
            return None
        return best

    def _first_feedback_time(self, run: str) -> float | None:
        path = self.log_dir / f"{run}_feedback.csv"
        try:
            first = pd.read_csv(path, usecols=["t_s"], nrows=1)
            return float(first.t_s.iloc[0])
        except (OSError, ValueError, IndexError, KeyError):
            return None

    # --- one episode -----------------------------------------------------
    def series(self, run: str, t0: float | None, t1: float | None) -> dict[str, Any]:
        if run not in self.runs():
            raise FileNotFoundError(run)
        feedback = pd.read_csv(self.log_dir / f"{run}_feedback.csv")
        sends_path = self.log_dir / f"{run}_sends.csv"
        sends = pd.read_csv(sends_path) if sends_path.exists() else None
        if t0 is not None and t1 is not None:
            feedback = feedback[(feedback.t_s >= t0 - 0.5) & (feedback.t_s <= t1 + 0.5)]
            if sends is not None:
                sends = sends[(sends.t_s >= t0 - 0.5) & (sends.t_s <= t1 + 0.5)]
        if feedback.empty:
            return {"empty": True}
        origin = float(feedback.t_s.iloc[0])
        out: dict[str, Any] = {"empty": False, "stats": {}}

        def pick(frame: pd.DataFrame) -> pd.DataFrame:
            stride = max(1, math.ceil(len(frame) / MAX_POINTS))
            return frame.iloc[::stride]

        def column(frame: pd.DataFrame, name: str, scale: float = 1.0) -> list[float | None]:
            if name not in frame:
                return []
            return [_finite(v * scale) if not pd.isna(v) else None for v in frame[name].to_numpy()]

        fb = pick(feedback)
        out["feedback"] = {
            "t": [round(v - origin, 3) for v in fb.t_s.to_numpy()],
            "joints": [column(fb, f"meas_j{j}") for j in JOINTS],
            "torque_Nm": [column(fb, f"torque_mNm_j{j}", 1e-3) for j in JOINTS],
            "force_N": [column(fb, axis) for axis in ("tcp_force_x_N", "tcp_force_y_N", "tcp_force_z_N") if axis in fb],
        }
        # Summed joint speed on a 15 Hz grid (as the teleop comparison).
        t = feedback.t_s.to_numpy()
        q = feedback[[f"meas_j{j}" for j in JOINTS]].to_numpy()
        if len(t) > 2 and t[-1] - t[0] > 0.2:
            grid = np.arange(t[0], t[-1], 1 / 15)
            resampled = np.stack([np.interp(grid, t, q[:, i]) for i in range(6)], 1)
            speed = np.abs(np.diff(resampled, axis=0)).sum(1) * 15
            out["speed"] = {"t": [round(v - origin, 3) for v in grid[1:]], "deg_s": [round(v, 2) for v in speed]}
            out["stats"]["mean_speed_deg_s"] = round(float(speed.mean()), 1)
            out["stats"]["moving_pct"] = round(float((speed > MOVING_DEG_S).mean() * 100), 1)
        torque_cols = [f"torque_mNm_j{j}" for j in JOINTS if f"torque_mNm_j{j}" in feedback]
        if torque_cols and feedback[torque_cols].notna().any().any():
            out["stats"]["peak_torque_Nm"] = [
                _finite(np.nanmax(np.abs(feedback[c].to_numpy())) * 1e-3) for c in torque_cols
            ]
        force_cols = [c for c in ("tcp_force_x_N", "tcp_force_y_N", "tcp_force_z_N") if c in feedback]
        if force_cols and feedback[force_cols].notna().all(axis=1).any():
            magnitude = np.linalg.norm(feedback[force_cols].to_numpy(dtype=float), axis=1)
            out["stats"]["peak_force_N"] = _finite(np.nanmax(magnitude))
        if sends is not None and not sends.empty:
            sd = pick(sends)
            out["sends"] = {
                "t": [round(v - origin, 3) for v in sd.t_s.to_numpy()],
                "cmd": [column(sd, f"cmd_j{j}") for j in JOINTS],
                "delta": [column(sd, f"delta_j{j}") for j in JOINTS],
                "live": [int(v) for v in sd.live.to_numpy()],
            }
            out["stats"]["live_pct"] = round(float(sends.live.mean() * 100), 1)
            out["stats"]["arm_point_limited_pct"] = round(float(sends.limited.mean() * 100), 1)
            live = sends[sends.live == 1]
            if not live.empty:
                out["stats"]["peak_delta_deg"] = [
                    _finite(np.nanmax(np.abs(live[f"delta_j{j}"].to_numpy()))) for j in JOINTS
                ]
        return out

    # --- delete all ------------------------------------------------------
    def delete_targets(self) -> list[Path]:
        targets = []
        if self.log_dir.is_dir():
            targets += [f for f in self.log_dir.iterdir() if f.is_file() and f.suffix == ".csv"]
        if self.capture_dir.is_dir():
            targets += [f for f in self.capture_dir.iterdir() if f.is_file() and CAPTURE_RE.match(f.name)]
        return sorted(targets)

    def delete_all(self) -> int:
        targets = self.delete_targets()
        for path in targets:
            path.unlink()
        return len(targets)

    def delete_episode(self, episode_id: str) -> dict[str, Any]:
        """Remove one episode: its start frames, its episodes.csv row, and its rows
        in the run's CSV logs. A run left with no episodes is removed entirely."""
        episode = next((e for e in self.episodes() if e["id"] == episode_id), None)
        if episode is None:
            raise KeyError(f"episode {episode_id} not found (refresh the page)")
        run = episode["run"]
        runs = self.runs()
        if run is not None and runs and run == runs[-1] and rollout_running():
            raise RuntimeError("this episode's run is still being recorded; stop the rollout first")
        removed: dict[str, Any] = {"frames": 0, "feedback_rows": 0, "sends_rows": 0, "episode_row": False}
        for name in episode["frames"].values():
            (self.capture_dir / name).unlink(missing_ok=True)
            removed["frames"] += 1
        if episode_id.startswith("tag"):
            removed["episode_row"] = self._drop_episode_row(episode["row_key"])
        t0, t1 = episode["t0"], episode["t1"]
        if run is not None and t0 is not None and t1 is not None:
            # episodes.csv stores times to 1 ms; widen so the first and last rows are not left behind.
            t0, t1 = t0 - WINDOW_MARGIN_S, t1 + WINDOW_MARGIN_S
            generation = episode.get("generation")
            removed["feedback_rows"] = _drop_csv_rows(
                self.log_dir / f"{run}_feedback.csv", lambda row: t0 <= float(row["t_s"]) <= t1
            )
            removed["sends_rows"] = _drop_csv_rows(
                self.log_dir / f"{run}_sends.csv",
                (lambda row: int(row["generation"]) == generation)
                if generation is not None
                else (lambda row: t0 <= float(row["t_s"]) <= t1),
            )
            if not any(e["run"] == run for e in self.episodes()):
                for suffix in ("feedback", "sends"):
                    (self.log_dir / f"{run}_{suffix}.csv").unlink(missing_ok=True)
                removed["run_logs_removed"] = run
        return removed

    def _drop_episode_row(self, row_key: list[str]) -> bool:
        path = self.log_dir / "episodes.csv"
        with path.open(encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            fields, rows = reader.fieldnames or [], list(reader)
        kept = [r for r in rows if [r.get("start_time", ""), r.get("start_t_s", "")] != row_key]
        if len(kept) == len(rows):
            return False
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            writer.writerows(kept)
        temporary.replace(path)
        return True


def _drop_csv_rows(path: Path, drop: Any) -> int:
    """Rewrite ``path`` without the data rows ``drop(row)`` selects. The first
    data row is always kept: it anchors the run's wall-clock time."""
    if not path.exists():
        return 0
    with path.open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        fields, rows = reader.fieldnames or [], list(reader)
    kept = [row for index, row in enumerate(rows) if index == 0 or not drop(row)]
    if len(kept) == len(rows):
        return 0
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(kept)
    temporary.replace(path)
    return len(rows) - len(kept)


def rollout_running() -> bool:
    """True if a rollout.py process (not this viewer) is running."""
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / "cmdline").read_bytes().replace(b"\0", b" ")
        except OSError:
            continue
        if b"rollout.py" in cmdline and b"rollout_viewer.py" not in cmdline and b"uv run" not in cmdline:
            return True
    return False


class Handler(BaseHTTPRequestHandler):
    data: RolloutData

    def log_message(self, *_: Any) -> None:  # keep the terminal quiet
        pass

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, value: Any, status: int = 200) -> None:
        self._send(status, json.dumps(value, allow_nan=False).encode(), "application/json")

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        url = urlparse(self.path)
        query = parse_qs(url.query)
        try:
            if url.path == "/":
                self._send(200, PAGE.encode(), "text/html; charset=utf-8")
            elif url.path == "/api/episodes":
                episodes = self.data.episodes()
                self._json(
                    {
                        "episodes": episodes,
                        "log_dir": str(self.data.log_dir.resolve()),
                        "capture_dir": str(self.data.capture_dir.resolve()),
                        "files": len(self.data.delete_targets()),
                        "rollout_running": rollout_running(),
                    }
                )
            elif url.path == "/api/series":
                run = query.get("run", [""])[0]
                t0 = float(query["t0"][0]) if query.get("t0", [""])[0] else None
                t1 = float(query["t1"][0]) if query.get("t1", [""])[0] else None
                self._json(self.data.series(run, t0, t1))
            elif url.path == "/api/gif_prompts":
                self._json({"prompts": self.data.gif_prompts()})
            elif url.path == "/api/initial_state_gif":
                self._send(200, self.data.initial_state_gif(query.get("prompt", [""])[0]), "image/gif")
            elif url.path.startswith("/captures/"):
                name = url.path.removeprefix("/captures/")
                path = self.data.capture_dir / name
                if not CAPTURE_RE.match(name) or not path.is_file():
                    self._send(404, b"not found", "text/plain")
                    return
                self._send(200, path.read_bytes(), "image/png")
            else:
                self._send(404, b"not found", "text/plain")
        except FileNotFoundError:
            self._send(404, b"not found", "text/plain")
        except Exception as exc:  # report to the page instead of dropping the connection
            self._json({"error": str(exc)}, 500)

    def do_POST(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler API)
        path = urlparse(self.path).path
        length = int(self.headers.get("Content-Length", "0"))
        try:
            body = json.loads(self.rfile.read(length) or b"{}")
        except json.JSONDecodeError:
            body = {}
        if path == "/api/delete_all":
            if body.get("confirm") != "DELETE":
                self._json({"error": "type DELETE to confirm"}, 400)
                return
            self._json({"deleted": self.data.delete_all()})
        elif path == "/api/delete_episode":
            try:
                self._json({"removed": self.data.delete_episode(str(body.get("id", "")))})
            except (KeyError, RuntimeError) as exc:
                self._json({"error": str(exc).strip("'")}, 409)
        else:
            self._send(404, b"not found", "text/plain")


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TM7S rollout viewer</title>
<style>
  :root { --bg:#f6f7f9; --panel:#fff; --ink:#1d2330; --muted:#6b7280; --line:#e3e6eb;
          --ok:#1f8a4c; --bad:#c62f2f; --none:#8a8f98; --accent:#2f6fd6; }
  * { box-sizing: border-box; }
  body { margin:0; font:14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; color:var(--ink); background:var(--bg); }
  header { display:flex; align-items:center; gap:24px; padding:14px 22px; background:var(--panel); border-bottom:1px solid var(--line); }
  header h1 { font-size:17px; margin:0; font-weight:650; }
  .counts { display:flex; gap:18px; color:var(--muted); }
  .counts b { color:var(--ink); font-variant-numeric: tabular-nums; }
  .spacer { flex:1; }
  button { font:inherit; border:1px solid var(--line); background:var(--panel); border-radius:6px; padding:6px 12px; cursor:pointer; }
  button.danger { color:#fff; background:var(--bad); border-color:var(--bad); }
  button.danger-outline { color:var(--bad); border-color:#e7b4b4; }
  button.danger-outline:hover { background:#fdf0f0; }
  button:disabled { opacity:.5; cursor:default; }
  main { display:grid; grid-template-columns: 360px 1fr; height: calc(100vh - 57px); }
  #list { overflow:auto; border-right:1px solid var(--line); background:var(--panel); }
  .ep { padding:10px 16px; border-bottom:1px solid var(--line); cursor:pointer; }
  .ep:hover { background:#f2f5fa; }
  .ep.sel { background:#e8f0fd; }
  .ep .top { display:flex; justify-content:space-between; align-items:center; gap:8px; }
  .ep .time { font-variant-numeric: tabular-nums; }
  .ep .reason { color:var(--muted); font-size:12.5px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .badge { font-size:11.5px; font-weight:650; letter-spacing:.02em; padding:2px 8px; border-radius:99px; color:#fff; text-transform:uppercase; }
  .success { background:var(--ok); } .fail { background:var(--bad); } .untagged, .notag { background:var(--none); }
  #detail { overflow:auto; padding:18px 24px 40px; }
  .empty { color:var(--muted); padding:40px; text-align:center; }
  .meta { display:flex; flex-wrap:wrap; gap:6px 20px; color:var(--muted); margin:4px 0 14px; }
  .meta b { color:var(--ink); font-weight:550; }
  .frames { display:flex; gap:12px; margin-bottom:16px; }
  .frames figure { margin:0; flex:1; max-width:480px; }
  .frames img { width:100%; border-radius:6px; border:1px solid var(--line); display:block; }
  .frames figcaption { color:var(--muted); font-size:12px; margin-top:4px; }
  .tiles { display:grid; grid-template-columns: repeat(auto-fill, minmax(150px,1fr)); gap:10px; margin-bottom:18px; }
  .tile { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px 12px; }
  .tile .k { color:var(--muted); font-size:12px; }
  .tile .v { font-size:20px; font-weight:600; font-variant-numeric: tabular-nums; }
  .tile .v small { font-size:12px; color:var(--muted); font-weight:400; }
  .chart { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:10px 12px 6px; margin-bottom:14px; }
  .chart h3 { margin:0 0 2px; font-size:13.5px; font-weight:600; }
  .chart .sub { color:var(--muted); font-size:12px; margin-bottom:4px; }
  .legend { display:flex; flex-wrap:wrap; gap:4px 14px; font-size:12px; color:var(--muted); margin-top:2px; }
  .legend i { display:inline-block; width:14px; height:3px; border-radius:2px; vertical-align:middle; margin-right:5px; }
  canvas { width:100%; height:220px; display:block; }
  dialog { border:1px solid var(--line); border-radius:10px; padding:20px 22px; max-width:460px; }
  dialog h2 { margin:0 0 8px; font-size:16px; }
  dialog p { margin:6px 0; color:var(--muted); }
  dialog .warn { color:var(--bad); font-weight:600; }
  dialog input { font:inherit; width:100%; padding:7px 9px; border:1px solid var(--line); border-radius:6px; margin:10px 0 14px; }
  dialog .row { display:flex; justify-content:flex-end; gap:8px; }
  .summary { border-collapse:collapse; background:var(--panel); border:1px solid var(--line); border-radius:8px; width:100%; max-width:980px; }
  .summary th, .summary td { padding:8px 12px; border-bottom:1px solid var(--line); text-align:right; font-variant-numeric: tabular-nums; }
  .summary th:first-child, .summary td:first-child { text-align:left; }
  .summary th { color:var(--muted); font-weight:550; font-size:12.5px; }
  .summary tr.total td { font-weight:650; border-bottom:none; background:#f2f5fa; }
  .note { color:var(--muted); font-size:12.5px; margin-top:8px; }
  #gif-dialog { max-width:min(1000px, 94vw); }
  #gif-dialog select { font:inherit; width:100%; padding:7px 9px; border:1px solid var(--line); border-radius:6px; margin:10px 0 14px; }
  #gif-out img { max-width:100%; border-radius:6px; border:1px solid var(--line); display:block; margin-bottom:10px; }
</style>
</head>
<body>
<header>
  <h1>TM7S rollout viewer</h1>
  <div class="counts" id="counts"></div>
  <div class="spacer"></div>
  <button id="summary">Summary</button>
  <button id="refresh">Refresh</button>
  <button id="gif">Initial-state GIF</button>
  <button class="danger" id="delete">Delete all</button>
</header>
<main>
  <div id="list"></div>
  <div id="detail"><div class="empty">Select an episode.</div></div>
</main>
<dialog id="confirm">
  <h2>Delete all rollout data?</h2>
  <p id="confirm-what"></p>
  <p class="warn" id="confirm-running" hidden>A rollout is running now; its open log files will be lost.</p>
  <p>This cannot be undone. Type <b>DELETE</b> to confirm.</p>
  <input id="confirm-text" autocomplete="off">
  <div class="row"><button id="confirm-cancel">Cancel</button><button class="danger" id="confirm-ok" disabled>Delete all</button></div>
</dialog>
<dialog id="gif-dialog">
  <h2>Initial-state GIF</h2>
  <p>Table-camera start frames (at S) of every episode with this instruction, oldest first.</p>
  <select id="gif-prompt"></select>
  <div id="gif-out"></div>
  <div class="row"><button id="gif-close">Close</button><a id="gif-download" hidden><button>Download</button></a><button id="gif-make">Generate</button></div>
</dialog>
<script>
const COLORS = ["#2f6fd6", "#e07b18", "#1f8a4c", "#c62f2f", "#7b4fc9", "#0f9aa8"];
let state = { episodes: [], selected: null };

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const badgeClass = (o) => (o === "success" ? "success" : o === "fail" ? "fail" : o === "no tag" ? "notag" : "untagged");

async function load() {
  const res = await fetch("/api/episodes");
  const data = await res.json();
  state.episodes = data.episodes;
  state.meta = data;
  const n = (o) => data.episodes.filter((e) => e.outcome === o).length;
  const ok = n("success"), bad = n("fail");
  const rate = ok + bad ? Math.round((100 * ok) / (ok + bad)) + "%" : "-";
  $("counts").innerHTML = `<span>Episodes <b>${data.episodes.length}</b></span><span>Success <b>${ok}</b></span>` +
    `<span>Fail <b>${bad}</b></span><span>Success rate <b>${rate}</b></span>`;
  $("delete").disabled = data.files === 0;
  renderList();
  if (state.selected && !state.episodes.find((e) => e.id === state.selected)) state.selected = null;
  if (!state.selected) renderSummary();
}

function renderSummary() {
  if (!state.episodes.length) { $("detail").innerHTML = '<div class="empty">No rollout data yet.</div>'; return; }
  const groups = new Map();
  for (const e of state.episodes) {
    const p = e.prompt || "(no prompt)";
    if (!groups.has(p)) groups.set(p, { success: 0, fail: 0, other: 0 });
    const g = groups.get(p);
    if (e.outcome === "success") g.success++; else if (e.outcome === "fail") g.fail++; else g.other++;
  }
  const rate = (g) => (g.success + g.fail ? Math.round((100 * g.success) / (g.success + g.fail)) + "%" : "-");
  const row = (name, g, cls = "") => `<tr class="${cls}"><td>${esc(name)}</td><td>${g.success}</td><td>${g.fail}</td>` +
    `<td>${g.other}</td><td>${rate(g)}</td></tr>`;
  const total = { success: 0, fail: 0, other: 0 };
  for (const g of groups.values()) { total.success += g.success; total.fail += g.fail; total.other += g.other; }
  const rows = [...groups].sort((a, b) => (b[1].success + b[1].fail + b[1].other) - (a[1].success + a[1].fail + a[1].other));
  $("detail").innerHTML = `<h2 style="margin:0 0 12px;font-size:18px">Success rate by task instruction</h2>
    <table class="summary"><thead><tr><th>Task instruction</th><th>Success</th><th>Fail</th><th>Untagged</th><th>Success rate</th></tr></thead>
    <tbody>${rows.map(([p, g]) => row(p, g)).join("")}${row("Overall", total, "total")}</tbody></table>
    <div class="note">Success rate = success / (success + fail); untagged episodes are not counted. Select an episode on the left for its details.</div>`;
}

function renderList() {
  $("list").innerHTML = state.episodes.map((e) => `
    <div class="ep ${e.id === state.selected ? "sel" : ""}" data-id="${esc(e.id)}">
      <div class="top"><span class="time">${esc(e.start_time)}</span><span class="badge ${badgeClass(e.outcome)}">${esc(e.outcome)}</span></div>
      <div class="reason">${e.duration_s != null ? esc(e.duration_s) + " s · " : ""}${esc(e.stop_reason || (e.outcome === "no tag" ? "recorded before tagging" : ""))}</div>
    </div>`).join("");
  document.querySelectorAll(".ep").forEach((el) => el.addEventListener("click", () => select(el.dataset.id)));
}

async function select(id) {
  state.selected = id;
  renderList();
  const e = state.episodes.find((x) => x.id === id);
  const s = e.settings || {};
  const metaItems = [
    ["Outcome", e.outcome], ["Stop", e.stop_reason], ["Prompt", e.prompt], ["Policy steps", e.policy_steps],
    ["Mode", s.actuation], ["Overlap", s.overlap_steps], ["Exposure", s.camera_exposure], ["Joint cap", s.max_joint_speed_deg_s && s.max_joint_speed_deg_s + " deg/s"],
    ["Arm-point cap", s.max_arm_point_speed_mm_s && s.max_arm_point_speed_mm_s + " mm/s"], ["Run", e.run],
  ].filter(([, v]) => v !== undefined && v !== null && v !== "");
  const frames = Object.entries(e.frames || {}).map(([view, file]) =>
    `<figure><img src="/captures/${encodeURIComponent(file)}" alt="${view} start frame"><figcaption>${view} at S</figcaption></figure>`).join("");
  $("detail").innerHTML = `
    <div style="display:flex;align-items:center;gap:12px">
      <h2 style="margin:0;font-size:18px">${esc(e.start_time)} <span class="badge ${badgeClass(e.outcome)}">${esc(e.outcome)}</span></h2>
      <span class="spacer"></span><button class="danger-outline" id="delete-episode">Delete episode</button>
    </div>
    <div class="meta">${metaItems.map(([k, v]) => `<span>${k}: <b>${esc(v)}</b></span>`).join("")}</div>
    ${frames ? `<div class="frames">${frames}</div>` : ""}
    <div id="tiles" class="tiles"></div><div id="charts">${e.run ? '<div class="empty">Loading…</div>' : '<div class="empty">No log files for this episode.</div>'}</div>`;
  $("delete-episode").onclick = () => deleteEpisode(e);
  if (!e.run) return;
  const q = new URLSearchParams({ run: e.run, t0: e.t0 ?? "", t1: e.t1 ?? "" });
  const data = await (await fetch("/api/series?" + q)).json();
  if (state.selected !== id) return;
  if (data.error || data.empty) { $("charts").innerHTML = `<div class="empty">${esc(data.error || "No samples in this window.")}</div>`; return; }
  renderTiles(data.stats);
  renderCharts(data);
}

function renderTiles(st) {
  const fmt = (v, d = 1) => (v == null ? "-" : Number(v).toFixed(d));
  const arr = (a, d = 1) => (a ? a.map((v) => fmt(v, d)).join(" / ") : "-");
  const tiles = [
    ["Mean joint speed", fmt(st.mean_speed_deg_s), "deg/s (teleop 25.7)"],
    ["Time moving", fmt(st.moving_pct, 0), "%"],
    ["Steps live", fmt(st.live_pct, 0), "%"],
    ["Arm-point limited", fmt(st.arm_point_limited_pct), "% of sends"],
    ["Peak TCP force", fmt(st.peak_force_N), "N"],
  ];
  $("tiles").innerHTML = tiles.map(([k, v, u]) => `<div class="tile"><div class="k">${k}</div><div class="v">${v} <small>${u}</small></div></div>`).join("") +
    `<div class="tile" style="grid-column: span 2"><div class="k">Peak |delta| J1-J6 (deg)</div><div class="v" style="font-size:15px">${arr(st.peak_delta_deg, 2)}</div></div>` +
    `<div class="tile" style="grid-column: span 2"><div class="k">Peak |torque| J1-J6 (Nm)</div><div class="v" style="font-size:15px">${arr(st.peak_torque_Nm)}</div></div>`;
}

function chartBox(title, sub, names, colors, dashedNote) {
  const div = document.createElement("div");
  div.className = "chart";
  div.innerHTML = `<h3>${title}</h3><div class="sub">${sub}</div><canvas></canvas><div class="legend">` +
    names.map((n, i) => `<span><i style="background:${colors[i]}"></i>${n}</span>`).join("") + (dashedNote ? `<span>${dashedNote}</span>` : "") + `</div>`;
  $("charts").appendChild(div);
  return div.querySelector("canvas");
}

function renderCharts(d) {
  $("charts").innerHTML = "";
  const J = ["J1", "J2", "J3", "J4", "J5", "J6"];
  const fb = d.feedback, sd = d.sends;
  // Joint positions: measured solid, command dashed, each joint offset to its start for readability.
  const joints = fb.joints.map((s, i) => ({ t: fb.t, y: rel(s), color: COLORS[i] }));
  const cmds = sd ? sd.cmd.map((s, i) => ({ t: sd.t, y: relTo(s, fb.joints[i]), color: COLORS[i], dash: true })) : [];
  drawChart(chartBox("Joint positions", "change from episode start (deg); measured solid, command dashed", J, COLORS, sd ? "- - command" : ""),
    [...cmds, ...joints], { unit: "deg", live: sd });
  if (d.speed) drawChart(chartBox("Summed joint speed", "sum of |joint speed| over J1-J6 (deg/s); grey line = teleop mean 25.7", ["measured"], ["#1d2330"]),
    [{ t: d.speed.t, y: d.speed.deg_s, color: "#1d2330" }], { unit: "deg/s", ref: 25.7, live: sd, zero: true });
  if (sd) drawChart(chartBox("Policy delta per step", "commanded lead over measured joints (deg); blank while no step is live", J, COLORS),
    sd.delta.map((s, i) => ({ t: sd.t, y: s, color: COLORS[i] })), { unit: "deg" });
  if (fb.torque_Nm.some((s) => s.some((v) => v != null)))
    drawChart(chartBox("Joint torque", "TMRTS Joint_Torque (Nm)", J, COLORS), fb.torque_Nm.map((s, i) => ({ t: fb.t, y: s, color: COLORS[i] })), { unit: "Nm" });
  if (fb.force_N.length === 3 && fb.force_N[0].some((v) => v != null))
    drawChart(chartBox("TCP force", "TMRTS TCP_Force (N)", ["x", "y", "z"], COLORS.slice(0, 3)),
      fb.force_N.map((s, i) => ({ t: fb.t, y: s, color: COLORS[i] })), { unit: "N" });
}

function rel(s) { const b = s.find((v) => v != null); return s.map((v) => (v == null ? null : v - b)); }
function relTo(s, ref) { const b = ref.find((v) => v != null); return s.map((v) => (v == null ? null : v - b)); }

function drawChart(canvas, series, opt) {
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  canvas.width = W * dpr; canvas.height = H * dpr;
  const ctx = canvas.getContext("2d"); ctx.scale(dpr, dpr);
  const pad = { l: 52, r: 12, t: 8, b: 26 };
  let tmin = Infinity, tmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  for (const s of series) s.t.forEach((t, i) => { const y = s.y[i]; if (y == null) return; tmin = Math.min(tmin, t); tmax = Math.max(tmax, t); ymin = Math.min(ymin, y); ymax = Math.max(ymax, y); });
  if (opt.ref != null) { ymax = Math.max(ymax, opt.ref); }
  if (opt.zero) ymin = Math.min(ymin, 0);
  if (!isFinite(tmin)) { ctx.fillStyle = "#6b7280"; ctx.fillText("no data", W / 2 - 20, H / 2); return; }
  if (ymax - ymin < 1e-6) { ymax += 1; ymin -= 1; }
  const yr = ymax - ymin; ymin -= yr * 0.05; ymax += yr * 0.05;
  const X = (t) => pad.l + ((t - tmin) / (tmax - tmin || 1)) * (W - pad.l - pad.r);
  const Y = (y) => pad.t + (1 - (y - ymin) / (ymax - ymin)) * (H - pad.t - pad.b);
  const base = () => {
    ctx.clearRect(0, 0, W, H);
    ctx.font = "11px system-ui, sans-serif"; ctx.fillStyle = "#6b7280"; ctx.strokeStyle = "#eceef2"; ctx.lineWidth = 1;
    // live shading: periods with no live step (arm stopping or stopped)
    if (opt.live) {
      ctx.fillStyle = "rgba(198,47,47,0.07)";
      let start = null;
      opt.live.t.forEach((t, i) => { const off = !opt.live.live[i]; if (off && start == null) start = t; if ((!off || i === opt.live.t.length - 1) && start != null) { ctx.fillRect(X(start), pad.t, Math.max(1, X(t) - X(start)), H - pad.t - pad.b); start = null; } });
      ctx.fillStyle = "#6b7280";
    }
    for (const v of ticks(ymin, ymax, 5)) { ctx.beginPath(); ctx.moveTo(pad.l, Y(v)); ctx.lineTo(W - pad.r, Y(v)); ctx.stroke(); ctx.fillText(fmtTick(v), 6, Y(v) + 4); }
    for (const v of ticks(tmin, tmax, 8)) { ctx.fillText(fmtTick(v) + "s", X(v) - 10, H - 8); }
    if (opt.ref != null) { ctx.strokeStyle = "#a0a5ad"; ctx.setLineDash([4, 4]); ctx.beginPath(); ctx.moveTo(pad.l, Y(opt.ref)); ctx.lineTo(W - pad.r, Y(opt.ref)); ctx.stroke(); ctx.setLineDash([]); }
    for (const s of series) {
      ctx.strokeStyle = s.color; ctx.lineWidth = s.dash ? 1 : 1.6; ctx.setLineDash(s.dash ? [3, 3] : []); ctx.globalAlpha = s.dash ? 0.7 : 1;
      ctx.beginPath(); let pen = false;
      s.t.forEach((t, i) => { const y = s.y[i]; if (y == null) { pen = false; return; } if (pen) ctx.lineTo(X(t), Y(y)); else { ctx.moveTo(X(t), Y(y)); pen = true; } });
      ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1;
    }
  };
  base();
  canvas.onmousemove = (ev) => {
    const r = canvas.getBoundingClientRect(); const x = ev.clientX - r.left;
    if (x < pad.l || x > W - pad.r) { base(); return; }
    const t = tmin + ((x - pad.l) / (W - pad.l - pad.r)) * (tmax - tmin);
    base();
    ctx.strokeStyle = "#9aa0a8"; ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
    const vals = series.filter((s) => !s.dash).map((s) => { const i = nearest(s.t, t); return [s.color, s.y[i]]; });
    const text = `${t.toFixed(2)}s  ` + vals.map(([, v]) => (v == null ? "-" : v.toFixed(2))).join("  ");
    ctx.font = "11.5px system-ui, sans-serif"; const w = ctx.measureText(text).width + 12;
    const bx = Math.min(x + 8, W - pad.r - w);
    ctx.fillStyle = "rgba(255,255,255,0.95)"; ctx.fillRect(bx, pad.t + 2, w, 18); ctx.strokeStyle = "#d5d9df"; ctx.strokeRect(bx, pad.t + 2, w, 18);
    let cx = bx + 6; ctx.fillStyle = "#1d2330"; ctx.fillText(`${t.toFixed(2)}s`, cx, pad.t + 15); cx += ctx.measureText(`${t.toFixed(2)}s  `).width;
    for (const [c, v] of vals) { ctx.fillStyle = c; const s = (v == null ? "-" : v.toFixed(2)) + "  "; ctx.fillText(s, cx, pad.t + 15); cx += ctx.measureText(s).width; }
  };
  canvas.onmouseleave = base;
}
function nearest(arr, t) { let lo = 0, hi = arr.length - 1; while (hi - lo > 1) { const m = (lo + hi) >> 1; if (arr[m] < t) lo = m; else hi = m; } return Math.abs(arr[lo] - t) < Math.abs(arr[hi] - t) ? lo : hi; }
function ticks(a, b, n) { const step = niceStep((b - a) / n); const out = []; for (let v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(Math.abs(v) < step * 1e-6 ? 0 : v); return out; }
function niceStep(x) { const p = Math.pow(10, Math.floor(Math.log10(x || 1))); const m = x / p; return (m < 1.5 ? 1 : m < 3 ? 2 : m < 7 ? 5 : 10) * p; }
function fmtTick(v) { return Math.abs(v) >= 100 ? v.toFixed(0) : Math.abs(v) >= 10 ? v.toFixed(0) : v.toFixed(1); }

async function deleteEpisode(e) {
  const what = `${e.start_time} (${e.outcome}${e.duration_s != null ? ", " + e.duration_s + " s" : ""})`;
  if (!confirm(`Delete episode ${what}?\n\nRemoves its start frames, its row in episodes.csv, and its rows in the run's CSV logs. This cannot be undone.`)) return;
  const res = await fetch("/api/delete_episode", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ id: e.id }) });
  const out = await res.json();
  if (out.error) { alert(out.error); return; }
  state.selected = null;
  await load();
}

$("refresh").onclick = load;
$("summary").onclick = () => { state.selected = null; renderList(); renderSummary(); };
let gifUrl = null;
$("gif").onclick = async () => {
  const { prompts } = await (await fetch("/api/gif_prompts")).json();
  $("gif-prompt").innerHTML = prompts.length
    ? prompts.map((p) => `<option value="${esc(p.prompt)}">${esc(p.prompt)} (${p.count})</option>`).join("")
    : "<option disabled>No episodes with start frames yet</option>";
  $("gif-make").disabled = !prompts.length;
  $("gif-out").innerHTML = ""; $("gif-download").hidden = true;
  $("gif-dialog").showModal();
};
$("gif-prompt").onchange = () => { $("gif-out").innerHTML = ""; $("gif-download").hidden = true; };
$("gif-make").onclick = async () => {
  const prompt = $("gif-prompt").value;
  $("gif-make").disabled = true; $("gif-out").innerHTML = '<div class="empty">Generating…</div>';
  const res = await fetch("/api/initial_state_gif?" + new URLSearchParams({ prompt }));
  $("gif-make").disabled = false;
  if (!res.ok) { $("gif-out").innerHTML = '<div class="empty">Could not generate the GIF.</div>'; return; }
  if (gifUrl) URL.revokeObjectURL(gifUrl);
  gifUrl = URL.createObjectURL(await res.blob());
  $("gif-out").innerHTML = `<img src="${gifUrl}" alt="initial states">`;
  const slug = prompt.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_|_$/g, "") || "no_prompt";
  Object.assign($("gif-download"), { href: gifUrl, download: `init_states_${slug}.gif`, hidden: false });
};
$("gif-close").onclick = () => $("gif-dialog").close();
$("delete").onclick = () => {
  const m = state.meta;
  $("confirm-what").textContent = `${m.files} files: every CSV in ${m.log_dir} (including episodes.csv) and every start frame in ${m.capture_dir}.`;
  $("confirm-running").hidden = !m.rollout_running;
  $("confirm-text").value = ""; $("confirm-ok").disabled = true;
  $("confirm").showModal();
};
$("confirm-text").oninput = (e) => { $("confirm-ok").disabled = e.target.value !== "DELETE"; };
$("confirm-cancel").onclick = () => $("confirm").close();
$("confirm-ok").onclick = async () => {
  const res = await fetch("/api/delete_all", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ confirm: "DELETE" }) });
  const out = await res.json();
  $("confirm").close();
  state.selected = null;
  await load();
  if (out.error) alert(out.error);
};
window.addEventListener("resize", () => { if (state.selected) select(state.selected); });
load();
</script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--log-dir", type=Path, default=Path("rollout_logs"))
    parser.add_argument("--capture-dir", type=Path, default=Path("rollout_captures"))
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()
    Handler.data = RolloutData(args.log_dir, args.capture_dir)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Rollout viewer on http://127.0.0.1:{args.port}  (logs: {args.log_dir.resolve()}, Ctrl+C stops)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
