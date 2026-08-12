#!/usr/bin/env python3
"""Require real execution overlap between two provenance-labelled Legion tasks."""

import argparse
import csv
import glob
import os
import sys


DEFAULT_LEFT = "image-compositor.multi-instance/session=A/stage=render"
DEFAULT_RIGHT = "image-compositor.multi-instance/session=B/stage=render"
DEFAULT_TASK_TITLE_PREFIX = "multi_instance_render <"


def fail(message):
    print("LEGION_PROF_OVERLAP_FAIL: " + message, file=sys.stderr)
    return 1


def read_provenance(profile_dir, task_title_prefix):
    path = os.path.join(profile_dir, "legion_prof_ops.tsv")
    if not os.path.isfile(path):
        raise ValueError("missing {}".format(path))

    result = {}
    with open(path, "r", newline="") as stream:
        reader = csv.DictReader(stream, delimiter="\t")
        required = {"op_id", "provenance", "desc"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise ValueError(
                "{} lacks columns {} (found {})".format(
                    path, sorted(required), reader.fieldnames))
        for row in reader:
            op_id = row.get("op_id", "").strip()
            provenance = row.get("provenance", "").strip()
            description = row.get("desc", "").strip()
            # Runtime refinement/close operations can inherit a launcher's
            # provenance.  They are not application task executions and must
            # never satisfy the overlap gate.
            if (op_id and provenance and
                    description.startswith(task_title_prefix)):
                result[op_id] = provenance
    return result


def processor_identity(path, row):
    """Prefer processor id from the title, falling back to the TSV filename."""
    title = row.get("title", "")
    marker = " on Processor "
    if marker in title:
        return title.split(marker, 1)[1].split()[0]
    return os.path.basename(path)


def read_intervals(profile_dir, provenance_by_op, task_title_prefix):
    paths = sorted(glob.glob(os.path.join(profile_dir, "tsv", "Proc_*.tsv")))
    if not paths:
        raise ValueError("no processor TSV files under {}/tsv".format(profile_dir))

    intervals = []
    required = {"start", "end", "opacity", "op_id", "title"}
    for path in paths:
        with open(path, "r", newline="") as stream:
            reader = csv.DictReader(stream, delimiter="\t")
            if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                raise ValueError(
                    "{} lacks columns {} (found {})".format(
                        path, sorted(required), reader.fieldnames))
            for row in reader:
                op_id = row.get("op_id", "").strip()
                provenance = provenance_by_op.get(op_id)
                if provenance is None:
                    continue
                title = row.get("title", "").strip()
                if not title.startswith(task_title_prefix):
                    continue

                # Legion Prof splits a task around waits.  Opacity 1.0 is the
                # actively executing interval; waiting/ready rows are not proof
                # that the task occupied a processor.
                try:
                    opacity = float(row["opacity"])
                    start = float(row["start"])
                    end = float(row["end"])
                except (TypeError, ValueError):
                    continue
                if opacity < 0.999 or end <= start:
                    continue
                intervals.append({
                    "op_id": op_id,
                    "processor": processor_identity(path, row),
                    "provenance": provenance,
                    "start": start,
                    "end": end,
                    "title": title,
                })
    return intervals


def best_overlap(left, right, require_distinct_processors):
    best = None
    for lhs in left:
        for rhs in right:
            if lhs["op_id"] == rhs["op_id"]:
                continue
            if (require_distinct_processors and
                    lhs["processor"] == rhs["processor"]):
                continue
            overlap = min(lhs["end"], rhs["end"]) - max(
                lhs["start"], rhs["start"])
            if overlap <= 0:
                continue
            if best is None or overlap > best[0]:
                best = (overlap, lhs, rhs)
    return best


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Join Legion Prof operations to active processor intervals and "
            "require positive overlap between two provenance labels."))
    parser.add_argument("profile_dir", help="legion_prof.py output directory")
    parser.add_argument("--left", default=DEFAULT_LEFT,
                        help="substring identifying the first task group")
    parser.add_argument("--right", default=DEFAULT_RIGHT,
                        help="substring identifying the second task group")
    parser.add_argument("--min-overlap-us", type=float, default=1.0,
                        help="minimum active overlap in microseconds (default: 1)")
    parser.add_argument(
        "--task-title-prefix", default=DEFAULT_TASK_TITLE_PREFIX,
        help=("required operations/processor title prefix "
              "(default: %(default)r)"))
    parser.add_argument(
        "--allow-same-processor", action="store_true",
        help="do not require the overlapping rows to come from different processors")
    args = parser.parse_args(argv)

    if args.min_overlap_us <= 0:
        parser.error("--min-overlap-us must be positive")
    profile_dir = os.path.abspath(args.profile_dir)

    try:
        provenance_by_op = read_provenance(
            profile_dir, args.task_title_prefix)
        intervals = read_intervals(
            profile_dir, provenance_by_op, args.task_title_prefix)
    except (OSError, ValueError) as exc:
        return fail(str(exc))

    left = [item for item in intervals
            if args.left in item["provenance"] and "frame=0" in item["provenance"]]
    right = [item for item in intervals
             if args.right in item["provenance"] and "frame=0" in item["provenance"]]
    if not left:
        return fail("no active processor interval matched --left {!r}".format(args.left))
    if not right:
        return fail("no active processor interval matched --right {!r}".format(args.right))

    best = best_overlap(left, right, not args.allow_same_processor)
    if best is None:
        return fail(
            "matched {} left and {} right active intervals, but none overlap{}".format(
                len(left), len(right),
                " on distinct processors" if not args.allow_same_processor else ""))

    overlap, lhs, rhs = best
    if overlap < args.min_overlap_us:
        return fail(
            "maximum active overlap {:.6f} us is below {:.6f} us".format(
                overlap, args.min_overlap_us))

    print("LEGION_PROF_OVERLAP_PASS")
    print("overlap_us={:.6f}".format(overlap))
    print("left_op={} processor={} interval=[{}, {}] title={} provenance={}".format(
        lhs["op_id"], lhs["processor"], lhs["start"], lhs["end"],
        lhs["title"], lhs["provenance"]))
    print("right_op={} processor={} interval=[{}, {}] title={} provenance={}".format(
        rhs["op_id"], rhs["processor"], rhs["start"], rhs["end"],
        rhs["title"], rhs["provenance"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
