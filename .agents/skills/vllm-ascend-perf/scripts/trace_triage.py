#!/usr/bin/env python3
"""Triage complete-duration events in a bounded Chrome trace export."""

import argparse
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def positive_int(value):
    number = int(value)
    if number <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def finite_float(value):
    number = float(value)
    if not math.isfinite(number):
        raise argparse.ArgumentTypeError("must be finite")
    return number


def track_id(value):
    if type(value) not in (int, str):
        return None
    identifier = str(value)
    if not identifier or ":" in identifier or identifier.strip() != identifier:
        return None
    return identifier


def parse_track(value):
    pid, separator, tid = value.partition(":")
    if not separator or track_id(pid) is None or track_id(tid) is None:
        raise argparse.ArgumentTypeError("expected PID:TID as printed in discovery")
    return pid, tid


def read_events(path, max_mib):
    extension = path.name.lower()
    if extension.endswith(".json.gz"):
        open_file = gzip.open
    elif extension.endswith(".json"):
        open_file = open
    else:
        raise ValueError("expected a .json or .json.gz Chrome trace")

    limit = max_mib * 1024 * 1024
    with open_file(path, "rb") as source:
        data = source.read(limit + 1)
    if len(data) > limit:
        raise ValueError(
            f"trace exceeds {max_mib} MiB uncompressed; export a smaller trace "
            "or raise --max-mib if sufficient memory is available"
        )
    payload = json.loads(data.decode("utf-8-sig"))
    if isinstance(payload, dict):
        payload = payload.get("traceEvents")
    if not isinstance(payload, list):
        raise ValueError("expected an event array or an object with a traceEvents array")
    return payload


def number(value):
    if type(value) not in (float, int):
        return math.nan
    try:
        return float(value)
    except OverflowError:
        return math.nan


def inspect_events(events, start, end, selected, top):
    known_tracks = set()
    process_names = {}
    thread_names = {}
    track_counts = Counter()
    phase_counts = Counter()
    skipped = 0
    first = math.inf
    last = -math.inf
    intervals = defaultdict(list)

    for event in events:
        if not isinstance(event, dict):
            skipped += 1
            continue
        phase = event.get("ph")
        if not isinstance(phase, str):
            skipped += 1
            continue
        phase_counts[phase] += 1
        pid = track_id(event.get("pid"))
        tid = track_id(event.get("tid"))
        track = (pid, tid)
        name = event.get("name")
        if phase == "M":
            metadata = event.get("args")
            label = metadata.get("name") if isinstance(metadata, dict) else None
            if isinstance(label, str) and pid is not None:
                if name == "process_name":
                    process_names[pid] = label
                if name == "thread_name" and tid is not None:
                    thread_names[track] = label
        if phase != "X":
            continue

        left = number(event.get("ts"))
        duration = number(event.get("dur"))
        right = left + duration
        if (
            pid is None or tid is None
            or not (math.isfinite(left) and math.isfinite(right) and right > left)
        ):
            skipped += 1
            continue

        known_tracks.add(track)
        first = min(first, left)
        last = max(last, right)
        clipped_left = max(left, start)
        clipped_right = min(right, end)
        if clipped_right > clipped_left:
            track_counts[track] += 1
            if track in selected:
                event_name = name if isinstance(name, str) and name else "<unnamed>"
                intervals[track].append((clipped_left, clipped_right, event_name))

    if not known_tracks:
        raise ValueError("no valid positive-duration ph=X events with PID:TID; re-export a Chrome duration trace")
    missing_tracks = selected - known_tracks
    if missing_tracks:
        missing = ", ".join(":".join(track) for track in sorted(missing_tracks))
        raise ValueError(f"no valid ph=X events found for {missing}; run without --track to discover tracks")

    window_start = first if start == -math.inf else start
    window_end = last if end == math.inf else end
    if window_end <= window_start:
        raise ValueError("window has no positive span with inferred trace bounds; specify both limits")

    tracks = []
    for track in sorted(selected or track_counts):
        pid, tid = track
        row = {
            "track": f"{pid}:{tid}",
            "process_name": process_names.get(pid),
            "thread_name": thread_names.get(track),
            "intersecting_x_events": track_counts[track],
        }
        if selected:
            row.update(describe_intervals(intervals[track], top))
        tracks.append(row)

    return {
        "mode": "track_analysis" if selected else "track_discovery",
        "window_us": [window_start, window_end],
        "observed_x_bounds_us": [first, last],
        "phase_counts": dict(sorted(phase_counts.items())),
        "skipped_invalid_or_zero_duration_events": skipped,
        "tracks": tracks,
    }


def describe_intervals(intervals, top):
    by_name = defaultdict(list)
    merged = []
    for start, end, name in sorted(intervals):
        by_name[name].append(end - start)
        if merged and start <= merged[-1][1]:
            previous_start, previous_end = merged[-1]
            merged[-1] = (previous_start, max(previous_end, end))
        else:
            merged.append((start, end))

    rows = [
        {"name": name, "count": len(durations), "duration_sum_us": math.fsum(durations)}
        for name, durations in by_name.items()
    ]
    rows.sort(key=lambda row: (-row["duration_sum_us"], row["name"]))
    return {
        "duration_sum_us": math.fsum(row["duration_sum_us"] for row in rows),
        "interval_union_us": math.fsum(end - start for start, end in merged),
        "top_names": rows[:top],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Discover Chrome trace PID:TID tracks or summarize clipped complete events on selected tracks.",
        epilog=(
            "Only positive-duration complete events (ph=X) are analyzed. Chrome trace ts/dur are "
            "read as microseconds. Choose a steady-state window explicitly to exclude warmup; "
            "the script does not infer phases or align ranks. Duration sums can double-count "
            "overlap, and interval unions only measure recorded coverage on one track."
        ),
    )
    parser.add_argument("trace", type=Path, help="UTF-8 .json or .json.gz containing traceEvents or an event array")
    parser.add_argument(
        "--track", action="append", type=parse_track, default=[], metavar="PID:TID",
        help="summarize this exact track; repeat as needed, or omit to discover tracks",
    )
    parser.add_argument("--start-us", type=finite_float, default=-math.inf, help="window start in trace time")
    parser.add_argument("--end-us", type=finite_float, default=math.inf, help="window end in trace time")
    parser.add_argument("--top", type=positive_int, default=15, help="event names per selected track (default: 15)")
    parser.add_argument(
        "--max-mib", type=positive_int, default=64,
        help="maximum decompressed file size in MiB (default: 64); parsing uses additional memory",
    )
    args = parser.parse_args()
    if args.end_us <= args.start_us:
        parser.error("--end-us must be greater than --start-us")

    try:
        events = read_events(args.trace, args.max_mib)
        report = inspect_events(events, args.start_us, args.end_us, set(args.track), args.top)
        print(json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False))
    except (ValueError, OSError, EOFError, OverflowError, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
