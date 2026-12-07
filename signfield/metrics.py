"""Watermark accuracy, theoretical detection thresholds, and run summaries."""

import csv
import json
import math
from statistics import fmean, median, pstdev

from .io import save_json


def anchor_accuracy(latent, anchor, mask, valid_mask=None):
    mask = mask.expand_as(latent).bool()
    if valid_mask is not None:
        mask = mask & (valid_mask > 0.5)
    correct = ((latent > 0) == (anchor > 0)) & mask
    return float((correct.sum() / mask.sum().clamp_min(1)).item())


def detection_thresholds(length, target_fpr, users):
    if length < 1 or users < 1 or not 0 < target_fpr < 1:
        raise ValueError(
            "Detection requires a positive user count and a false-positive rate in (0, 1)."
        )
    tail = [0.0] * (length + 2)
    normalizer = math.lgamma(length + 1) - length * math.log(2)
    for matches in range(length, -1, -1):
        log_mass = normalizer - math.lgamma(matches + 1) - math.lgamma(length - matches + 1)
        tail[matches] = min(1.0, tail[matches + 1] + math.exp(log_mass))
    detection = next(i for i, p in enumerate(tail) if p <= target_fpr)
    traceability = next(i for i, p in enumerate(tail) if p <= target_fpr / users)
    return {
        "m_onebit": detection,
        "m_bits": traceability,
        "tau_onebit": detection / length,
        "tau_bits": traceability / length,
        "theoretical_fpr_onebit": tail[detection],
        "theoretical_fpr_bits_union_bound": users * tail[traceability],
    }


def _statistics(values):
    if not values:
        return None
    return {
        "N": len(values),
        "mean": fmean(values),
        "std": pstdev(values),
        "min": min(values),
        "median": median(values),
        "max": max(values),
    }


def _group_summary(rows):
    def collect(name):
        return [row[name] for row in rows if row[name] is not None]

    detection, traceability = collect("detect_onebit"), collect("detect_bits")
    return {
        "N": len(rows),
        "TruncBitAcc": _statistics(collect("trunc_bit_acc")),
        "RawBitAcc": _statistics(collect("raw_bit_acc")),
        "InitialTruncBitAcc_before_refine": _statistics(collect("initial_trunc_bit_acc")),
        "VoteKeepRatio": _statistics(collect("vote_keep_ratio")),
        "AnchorBefore": _statistics(collect("anchor_before")),
        "AnchorAfter": _statistics(collect("anchor_after")),
        "AnchorGain": _statistics(collect("anchor_gain")),
        "RefineAcceptedRate": fmean(collect("refine_accepted")),
        "TPR_detection": fmean(detection) if detection else None,
        "TPR_traceability": fmean(traceability) if traceability else None,
    }


def write_metrics(directory, rows, thresholds, config):
    with (directory / "metrics_per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            {
                name: (
                    json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list))
                    else value
                )
                for name, value in row.items()
            }
            for row in rows
        )
    with (directory / "metrics_per_sample.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    grouped = {}
    for row in rows:
        grouped.setdefault(row["attack"], []).append(row)
    per_attack = {attack: _group_summary(group) for attack, group in sorted(grouped.items())}
    overall = _group_summary(rows)
    summary = {
        "config": config,
        "thresholds": thresholds,
        "overall": overall,
        "per_attack": per_attack,
    }
    save_json(directory / "metrics_summary.json", summary)
    lines = ["Watermark evaluation", ""]
    for name, group in [("Overall", overall), *per_attack.items()]:
        accuracy = group["TruncBitAcc"]
        line = f"{name} (N={group['N']})"
        if accuracy is not None:
            line += (
                f"  BitAcc={accuracy['mean']:.6f}  "
                f"TPR_detection={group['TPR_detection']:.6f}  "
                f"TPR_traceability={group['TPR_traceability']:.6f}"
            )
        lines.append(line)
    (directory / "metrics_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
