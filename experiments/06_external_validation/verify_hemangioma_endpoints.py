#!/usr/bin/env python3
"""Check automatically located hemangioma caliper endpoints against blind hand transcription.

extract_caliper_proxy.py locates hemangioma caliper endpoints with no human input. This tool
queues a seeded random sample of the 380 marked twins behind the twin_diff proxy masks, plus a
few hand-picked outliers reported separately, and asks the person transcribing to click both
caliper centers without seeing the automatic endpoints. The report compares the two.

    python3 experiments/06_external_validation/verify_hemangioma_endpoints.py transcribe
    python3 experiments/06_external_validation/verify_hemangioma_endpoints.py report
"""

import argparse
import importlib.util
import json
import math
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DEFAULT_SOURCE = HERE / "SMC-LUD Liver Ultrasound Dataset (HCC vs Hemangioma)"
DEFAULT_REFERENCE = HERE / "reference" / "smc_lud_reference.json"
DEFAULT_PAIRS = REPO / "archives/06_external_validation/caliper/prepared/twin_pairs.json"
DEFAULT_TRANSCRIPTIONS = REPO / "archives/06_external_validation/proxy_masks/automatic/endpoint_verification.json"
SAMPLE_SIZE = 30
SEED = 20261130
# Clean cases whose automatic marks looked questionable on a thumbnail review: a dashed
# measurement line between the calipers, and "1" labels touching the crosshair.
OUTLIER_CLEAN_CASES = ("smc_Hem_493_c4d7ba87", "smc_Hem_241_4d0f12d7",
                       "smc_Hem_415_ef72643f", "smc_Hem_427_b8692185")
FLAG_FRACTION_OF_DIAMETER = 0.10
INSTRUCTIONS = ("click both caliper centers, Enter = save | x = exclude | u = undo click | q = quit\n"
                "Exclude unless there is exactly one pair of marks on one lesion.")


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


transcribe_calipers = load_sibling("transcribe_calipers")
extract_caliper_proxy = load_sibling("extract_caliper_proxy")
require = transcribe_calipers.require


def select_queue(pairs, sample_size=SAMPLE_SIZE, seed=SEED, outliers=OUTLIER_CLEAN_CASES):
    """Seeded random sample (outliers excluded) plus the outliers, shuffled together."""
    by_clean = {pair["clean_case"]: pair for pair in pairs}
    require(all(case in by_clean for case in outliers), "Outlier case has no twin pair")
    pool = sorted(case for case in by_clean if case not in outliers)
    rng = random.Random(seed)
    sampled = rng.sample(pool, sample_size)
    queue = [{**by_clean[case], "group": "random"} for case in sampled]
    queue += [{**by_clean[case], "group": "outlier"} for case in outliers]
    rng.shuffle(queue)
    return queue


def load_transcriptions(path, queue):
    selection = [[item["caliper_case"], item["group"]] for item in queue]
    if not path.is_file():
        return {"schema_version": 1, "class": "Hemangioma", "subset": "caliper", "seed": SEED,
                "selection": selection, "records": []}
    transcriptions = json.loads(path.read_text())
    require(transcriptions["schema_version"] == 1, "Unsupported transcription schema")
    require(transcriptions["selection"] == selection, f"{path} was started with a different selection")
    return transcriptions


def automatic_endpoints(source, reference, pair):
    """Recompute the two mark centroids exactly as extract_caliper_proxy.py does."""
    clean, caliper = reference[pair["clean_case"]], reference[pair["caliper_case"]]
    marks, mark_in_clean = extract_caliper_proxy.extract_marks_from_diff(
        source / clean["source_relative_path"], source / caliper["source_relative_path"])
    marks = extract_caliper_proxy.filter_corner_blobs(marks, clean["height"], clean["width"])
    require(not mark_in_clean and len(marks) == 2, f"{pair['clean_case']}: not a usable twin pair")
    return [list(mark["centroid"]) for mark in marks]


def circle_iou(a, b, height, width):
    def disk(points):
        (y0, x0), (y1, x1) = points
        return extract_caliper_proxy.render_proxy_mask(
            (y0 + y1) / 2, (x0 + x1) / 2, math.hypot(y1 - y0, x1 - x0), height, width) > 0
    mask_a, mask_b = disk(a), disk(b)
    return float((mask_a & mask_b).sum() / (mask_a | mask_b).sum())


def compare(manual, automatic):
    """Endpoint errors under the better of the two point assignments, plus circle geometry."""
    def distance(p, q):
        return math.hypot(p[0] - q[0], p[1] - q[1])
    straight = [distance(manual[0], automatic[0]), distance(manual[1], automatic[1])]
    swapped = [distance(manual[0], automatic[1]), distance(manual[1], automatic[0])]
    errors = min(straight, swapped, key=sum)
    diameter_auto = distance(*automatic)
    diameter_manual = distance(*manual)
    center_auto = [(automatic[0][i] + automatic[1][i]) / 2 for i in (0, 1)]
    center_manual = [(manual[0][i] + manual[1][i]) / 2 for i in (0, 1)]
    return {"max_endpoint_error_px": max(errors), "mean_endpoint_error_px": sum(errors) / 2,
            "max_endpoint_error_fraction": max(errors) / diameter_auto,
            "center_offset_px": distance(center_auto, center_manual),
            "diameter_ratio": diameter_manual / diameter_auto, "automatic_diameter_px": diameter_auto}


def build_report(transcriptions, pairs, reference, source):
    by_caliper = {pair["caliper_case"]: pair for pair in pairs}
    groups = dict(transcriptions["selection"])
    rows = []
    for record in transcriptions["records"]:
        pair = by_caliper[record["case"]]
        row = {"caliper_case": record["case"], "clean_case": pair["clean_case"],
               "group": groups[record["case"]], "status": record["status"]}
        if record["status"] == "pair":
            automatic = automatic_endpoints(source, reference, pair)
            image = reference[record["case"]]
            row.update(compare(record["points"], automatic))
            row["circle_iou"] = circle_iou(record["points"], automatic, image["height"], image["width"])
            row["flagged"] = row["max_endpoint_error_fraction"] > FLAG_FRACTION_OF_DIAMETER
        rows.append(row)
    summary = {}
    for group in ("random", "outlier"):
        group_rows = [row for row in rows if row["group"] == group]
        paired = [row for row in group_rows if row["status"] == "pair"]
        summary[group] = {
            "transcribed": len(group_rows), "excluded_by_transcriber": len(group_rows) - len(paired),
            "flagged": sum(row["flagged"] for row in paired),
            **{f"median_{key}": statistics.median(row[key] for row in paired) if paired else None
               for key in ("max_endpoint_error_px", "max_endpoint_error_fraction", "circle_iou")},
            "min_circle_iou": min((row["circle_iou"] for row in paired), default=None),
        }
    return {"schema_version": 1, "seed": transcriptions["seed"],
            "flag_rule": f"max endpoint error > {FLAG_FRACTION_OF_DIAMETER} x automatic diameter",
            "summary": summary, "cases": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("transcribe", "report"))
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--reference", type=Path, default=DEFAULT_REFERENCE)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--transcriptions", type=Path, default=DEFAULT_TRANSCRIPTIONS)
    args = parser.parse_args(argv)
    reference = {image["case"]: image for image in json.loads(args.reference.read_text())["images"]}
    pairs = json.loads(args.pairs.read_text())
    queue = select_queue(pairs)
    transcriptions = load_transcriptions(args.transcriptions, queue)
    if args.command == "transcribe":
        frames = [reference[item["caliper_case"]] for item in queue]
        transcribe_calipers.click_frames(frames, args.source, transcriptions, args.transcriptions,
                                         INSTRUCTIONS)
        return
    require(len(transcriptions["records"]) == len(queue), "Transcription is not finished")
    report = build_report(transcriptions, pairs, reference, args.source)
    out = args.transcriptions.with_name("endpoint_verification_report.json")
    out.write_text(json.dumps(report, indent=2) + "\n")
    for group, stats in report["summary"].items():
        print(group, json.dumps(stats))
    for row in report["cases"]:
        if row.get("flagged"):
            print(f"FLAGGED {row['group']} {row['caliper_case']}: max endpoint error "
                  f"{row['max_endpoint_error_px']:.1f}px ({row['max_endpoint_error_fraction']:.0%} of diameter)")
    print(f"Report: {out}")


if __name__ == "__main__":
    main()
