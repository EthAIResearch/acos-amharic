"""
Evaluation Script for Generative ByT5 ACOS Quadruple Extraction
================================================================
Generates predictions from a trained ByT5 model, parses structured quadruples,
and calculates comprehensive metrics (Full Quad, Explicit-only, Implicit-only,
ASTE Triplet, AOPE Pair, ACSE Triplet, Cat-Sent Pair, standalone ATE/OTE),
across strict exact match, clitic-normalized, and clitic+homophone-normalized views.

Usage:
    PYTHONPATH=src/stage_byt5_acos python src/stage_byt5_acos/evaluate.py \
        --checkpoint results/stage_byt5_acos/byt5_base_run1/best_model.pt \
        --config configs/stage_byt5_acos.yaml \
        --split test
"""
import argparse
import json
import os
import sys

import torch
import yaml
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(__file__))
from constrained_decoder import ACOSByteFSM
from dataset import ByT5ACOSDataset, collate_fn
from linearization import (
    CATEGORIES,
    calculate_metrics,
    compute_clitic_normalized_set_prf,
    compute_set_prf,
    extract_unique_spans_from_quads,
    load_categories_from_label_space,
    normalize_amharic_clitics,
    parse_target_to_quads,
)
from model import ByT5ACOSModel


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate ByT5 ACOS Quadruple Extraction model.")
    parser.add_argument("--config", default="configs/stage_byt5_acos.yaml", help="Path to config YAML")
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint best_model.pt")
    parser.add_argument("--label_space", default=None, help="Path to label_space.json")
    parser.add_argument("--split", choices=["dev", "test", "both"], default="test", help="Split to evaluate")
    parser.add_argument("--batch_size", type=int, default=16, help="Generation batch size")
    parser.add_argument("--num_beams", type=int, default=None, help="Beam size for generation (1 = greedy, 4 = beam search)")
    parser.add_argument("--length_penalty", type=float, default=None, help="Length penalty for beam search")
    parser.add_argument("--repetition_penalty", type=float, default=None, help="Repetition penalty for generation")
    parser.add_argument("--constrained", dest="constrained", action="store_true", default=None,
                        help="Enable byte-level FSM constrained decoding")
    parser.add_argument("--no_constrained", dest="constrained", action="store_false",
                        help="Disable byte-level FSM constrained decoding")
    parser.add_argument("--no_span_constraints", action="store_true",
                        help="When --constrained is active, disable source-substring grounding in Aspect/Opinion slots")
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16", "fp32"], help="Inference precision")
    parser.add_argument("--output_file", default=None, help="Path to save evaluation metrics JSON")
    parser.add_argument("--device", default=None, help="Device (cuda or cpu)")
    return parser.parse_args()


def load_config(config_path: str) -> dict:
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _accumulate_task_counts(counts: dict, pred_quads: list, gold_quads: list, norm_fn=None, homophones: bool = False) -> None:
    """Updates TP/FP/FN counters for all ACOS subtasks for one sentence."""
    if norm_fn is None:
        def prf_fn(p, g):
            return compute_set_prf(p, g)
    else:
        def prf_fn(p, g):
            return compute_clitic_normalized_set_prf(p, g, normalize_homophones=homophones)

    tp, fp, fn = prf_fn(pred_quads, gold_quads)
    counts["full_quad"]["tp"] += tp
    counts["full_quad"]["fp"] += fp
    counts["full_quad"]["fn"] += fn

    pred_exp = [q for q in pred_quads if q[0] != "NULL" and q[3] != "NULL"]
    gold_exp = [q for q in gold_quads if q[0] != "NULL" and q[3] != "NULL"]
    tp_e, fp_e, fn_e = prf_fn(pred_exp, gold_exp)
    counts["explicit_quad"]["tp"] += tp_e
    counts["explicit_quad"]["fp"] += fp_e
    counts["explicit_quad"]["fn"] += fn_e

    pred_imp = [q for q in pred_quads if q[0] == "NULL" or q[3] == "NULL"]
    gold_imp = [q for q in gold_quads if q[0] == "NULL" or q[3] == "NULL"]
    tp_i, fp_i, fn_i = prf_fn(pred_imp, gold_imp)
    counts["implicit_quad"]["tp"] += tp_i
    counts["implicit_quad"]["fp"] += fp_i
    counts["implicit_quad"]["fn"] += fn_i

    pred_aope = [(q[0], q[3]) for q in pred_quads]
    gold_aope = [(q[0], q[3]) for q in gold_quads]
    tp_p, fp_p, fn_p = prf_fn(pred_aope, gold_aope)
    counts["aope"]["tp"] += tp_p
    counts["aope"]["fp"] += fp_p
    counts["aope"]["fn"] += fn_p

    pred_aste = [(q[0], q[2], q[3]) for q in pred_quads]
    gold_aste = [(q[0], q[2], q[3]) for q in gold_quads]
    tp_t, fp_t, fn_t = prf_fn(pred_aste, gold_aste)
    counts["aste"]["tp"] += tp_t
    counts["aste"]["fp"] += fp_t
    counts["aste"]["fn"] += fn_t

    pred_a, pred_o = extract_unique_spans_from_quads(pred_quads, normalize_fn=norm_fn)
    gold_a, gold_o = extract_unique_spans_from_quads(gold_quads, normalize_fn=norm_fn)
    tp_a, fp_a, fn_a = compute_set_prf(pred_a, gold_a)
    counts["ate"]["tp"] += tp_a
    counts["ate"]["fp"] += fp_a
    counts["ate"]["fn"] += fn_a

    tp_o, fp_o, fn_o = compute_set_prf(pred_o, gold_o)
    counts["ote"]["tp"] += tp_o
    counts["ote"]["fp"] += fp_o
    counts["ote"]["fn"] += fn_o

    if "acse" in counts:
        pred_acse = [(q[0], q[1], q[2]) for q in pred_quads]
        gold_acse = [(q[0], q[1], q[2]) for q in gold_quads]
        tp_c, fp_c, fn_c = prf_fn(pred_acse, gold_acse)
        counts["acse"]["tp"] += tp_c
        counts["acse"]["fp"] += fp_c
        counts["acse"]["fn"] += fn_c

    if "cat_sent" in counts:
        pred_cs = [(q[1], q[2]) for q in pred_quads]
        gold_cs = [(q[1], q[2]) for q in gold_quads]
        tp_s, fp_s, fn_s = compute_set_prf(pred_cs, gold_cs)
        counts["cat_sent"]["tp"] += tp_s
        counts["cat_sent"]["fp"] += fp_s
        counts["cat_sent"]["fn"] += fn_s


def _init_count_dict(include_cat_tasks: bool = True) -> dict[str, dict[str, int]]:
    keys = ["full_quad", "explicit_quad", "implicit_quad", "aope", "aste", "ate", "ote"]
    if include_cat_tasks:
        keys.extend(["acse", "cat_sent"])
    return {k: {"tp": 0, "fp": 0, "fn": 0} for k in keys}


def evaluate_byt5_model(
    model: ByT5ACOSModel,
    dataloader: DataLoader,
    tokenizer,
    device: torch.device,
    max_target_length: int = 256,
    num_beams: int = 1,
    length_penalty: float = 1.0,
    repetition_penalty: float = 1.2,
    constrained: bool = False,
    constrain_spans: bool = True,
    valid_categories: set[str] | None = None,
    precision: str = "bf16",
) -> dict:
    """
    Evaluates ByT5 model over a DataLoader and computes full ACOS metrics,
    including strict exact match, clitic-normalized match, and clitic+homophone-normalized match.
    """
    model.eval()
    active_categories = set(valid_categories) if valid_categories else set(CATEGORIES)

    counts = _init_count_dict(include_cat_tasks=True)
    counts_clitic = _init_count_dict(include_cat_tasks=False)
    counts_morph = _init_count_dict(include_cat_tasks=False)

    sample_predictions = []

    fsm = (
        ACOSByteFSM(tokenizer, categories=active_categories, constrain_spans=constrain_spans)
        if constrained else None
    )
    logits_processor = [fsm] if fsm is not None else None

    autocast_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if (device.type == "cuda" and precision == "bf16")
        else (
            torch.amp.autocast("cuda", dtype=torch.float16)
            if (device.type == "cuda" and precision == "fp16")
            else torch.nullcontext()
        )
    )

    with torch.no_grad():
        for batch in tqdm(dataloader, desc=f"Generating ACOS quads (beams={num_beams}, constrained={constrained})"):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            if fsm is not None:
                fsm.set_batch_sources(batch["raw_texts"])

            gen_kwargs = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "max_length": max_target_length,
                "num_beams": num_beams,
                "length_penalty": length_penalty,
                "repetition_penalty": repetition_penalty,
            }
            if logits_processor is not None:
                gen_kwargs["logits_processor"] = logits_processor

            with autocast_ctx:
                generated_ids = model.generate(**gen_kwargs)

            pred_texts = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)

            for pred_str, gold_quads, raw_text, gold_target_str in zip(
                pred_texts, batch["gold_quads"], batch["raw_texts"], batch["raw_targets"]
            ):
                pred_quads = parse_target_to_quads(pred_str, valid_categories=active_categories)

                _accumulate_task_counts(counts, pred_quads, gold_quads, norm_fn=None)
                _accumulate_task_counts(
                    counts_clitic,
                    pred_quads,
                    gold_quads,
                    norm_fn=lambda s: normalize_amharic_clitics(s, normalize_homophones=False),
                    homophones=False,
                )
                _accumulate_task_counts(
                    counts_morph,
                    pred_quads,
                    gold_quads,
                    norm_fn=lambda s: normalize_amharic_clitics(s, normalize_homophones=True),
                    homophones=True,
                )

                if len(sample_predictions) < 5:
                    sample_predictions.append({
                        "text": raw_text,
                        "pred_string": pred_str,
                        "gold_string": gold_target_str,
                        "pred_quads": pred_quads,
                        "gold_quads": gold_quads,
                    })

    strict_metrics = {
        task: calculate_metrics(v["tp"], v["fp"], v["fn"])
        for task, v in counts.items()
    }
    clitic_norm_metrics = {
        task: calculate_metrics(v["tp"], v["fp"], v["fn"])
        for task, v in counts_clitic.items()
    }
    morph_norm_metrics = {
        task: calculate_metrics(v["tp"], v["fp"], v["fn"])
        for task, v in counts_morph.items()
    }

    metrics = dict(strict_metrics)
    metrics["clitic_normalized"] = clitic_norm_metrics
    metrics["clitic_homophone_normalized"] = morph_norm_metrics
    metrics["sample_predictions"] = sample_predictions
    metrics["generation_config"] = {
        "num_beams": num_beams,
        "length_penalty": length_penalty,
        "repetition_penalty": repetition_penalty,
        "constrained": constrained,
        "constrain_spans": constrain_spans if constrained else False,
        "num_categories": len(active_categories),
    }
    return metrics


def _print_metric_block(title: str, metric_map: dict) -> None:
    task_labels = {
        "full_quad": "Full Quad (A,C,S,O)",
        "explicit_quad": "Explicit-only Quads",
        "implicit_quad": "Implicit-only Quads",
        "aste": "ASTE (A, S, O)",
        "aope": "AOPE (A, O)",
        "acse": "ACSE (A, C, S)",
        "cat_sent": "Pair (Category, Sent)",
        "ate": "Aspect Span (ATE)",
        "ote": "Opinion Span (OTE)",
    }
    print("\n" + "=" * 80)
    print(f"  {title}")
    print("=" * 80)
    print(f"  {'Task / Phenotype':<22} | {'Precision':<10} | {'Recall':<10} | {'F1':<10} | {'TP':<6} | {'FP':<6} | {'FN':<6}")
    print("-" * 80)
    for task_key, label in task_labels.items():
        if task_key in metric_map and isinstance(metric_map[task_key], dict) and "precision" in metric_map[task_key]:
            m = metric_map[task_key]
            print(
                f"  {label:<22} | {m['precision']*100:<9.2f}% | {m['recall']*100:<9.2f}% | "
                f"{m['f1']*100:<9.2f}% | {m['tp']:<6} | {m['fp']:<6} | {m['fn']:<6}"
            )
    print("=" * 80)


def print_metrics_table(metrics: dict, title: str = "ByT5 ACOS Evaluation Results"):
    _print_metric_block(f"{title} — Strict Exact Match", metrics)
    if "clitic_normalized" in metrics:
        _print_metric_block(f"{title} — Amharic Clitic-Normalized", metrics["clitic_normalized"])
    if "clitic_homophone_normalized" in metrics:
        _print_metric_block(f"{title} — Clitic + Homophone Normalized", metrics["clitic_homophone_normalized"])


def main():
    args = parse_args()
    cfg = load_config(args.config)

    model_name = cfg.get("model_name", "google/byt5-base")
    output_dir = cfg.get("output_dir", "results/stage_byt5_acos/byt5_base_run1")
    checkpoint_path = args.checkpoint or os.path.join(output_dir, "best_model.pt")

    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found at: {checkpoint_path}")

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)
    if args.precision == "auto":
        if device.type == "cuda":
            precision = "bf16" if torch.cuda.is_bf16_supported() else "fp32"
        else:
            precision = "fp32"
    else:
        if device.type != "cuda" and args.precision in {"bf16", "fp16"}:
            precision = "fp32"
        else:
            precision = args.precision

    eval_cfg = cfg.get("evaluation", {})
    num_beams = args.num_beams if args.num_beams is not None else eval_cfg.get("num_beams", 1)
    length_penalty = args.length_penalty if args.length_penalty is not None else eval_cfg.get("length_penalty", 1.0)
    repetition_penalty = args.repetition_penalty if args.repetition_penalty is not None else eval_cfg.get("repetition_penalty", 1.2)
    constrained = args.constrained if args.constrained is not None else eval_cfg.get("constrained", False)
    constrain_spans = not args.no_span_constraints

    data_cfg = cfg.get("data", {})
    label_space_path = args.label_space or data_cfg.get("label_space")
    sample_data_path = data_cfg.get("test") or data_cfg.get("train")
    valid_categories = load_categories_from_label_space(label_space_path, sample_data_path)

    print(f"Using device: {device} | Precision: {precision}")
    print(f"Taxonomy categories loaded: {len(valid_categories)}")
    print(
        f"Generation settings: beams={num_beams} | length_penalty={length_penalty} | "
        f"repetition_penalty={repetition_penalty} | constrained={constrained} | constrain_spans={constrain_spans}"
    )

    model_cfg = cfg.get("model", {})
    max_source_length = model_cfg.get("max_source_length", 1536)
    max_target_length = model_cfg.get("max_target_length", 256)
    canonical_ordering = cfg.get("canonical_ordering", True)

    splits_to_evaluate = ["dev", "test"] if args.split == "both" else [args.split]

    print(f"Loading tokenizer: {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"Loading model weights from {checkpoint_path}...")
    model = ByT5ACOSModel(model_name=model_name)
    loaded = torch.load(checkpoint_path, map_location=device)
    if isinstance(loaded, dict) and "model_state_dict" in loaded:
        model.load_state_dict(loaded["model_state_dict"])
    else:
        model.load_state_dict(loaded)
    model.to(device)

    for split in splits_to_evaluate:
        data_path = data_cfg.get(split, f"data/prepared_clean/{split}.jsonl")
        print(f"\nLoading {split.upper()} dataset from {data_path}...")
        dataset = ByT5ACOSDataset(
            data_path,
            tokenizer,
            max_source_length=max_source_length,
            max_target_length=max_target_length,
            canonical=canonical_ordering,
        )
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

        metrics = evaluate_byt5_model(
            model=model,
            dataloader=loader,
            tokenizer=tokenizer,
            device=device,
            max_target_length=max_target_length,
            num_beams=num_beams,
            length_penalty=length_penalty,
            repetition_penalty=repetition_penalty,
            constrained=constrained,
            constrain_spans=constrain_spans,
            valid_categories=valid_categories,
            precision=precision,
        )

        title_suffix = " (Constrained FSM)" if constrained else " (Standard)"
        print_metrics_table(metrics, title=f"ByT5 ACOS Evaluation ({split.upper()} Split){title_suffix}")

        if args.output_file:
            out_path = args.output_file
        else:
            suffix = "_constrained" if constrained else ""
            if num_beams > 1:
                suffix += f"_beam{num_beams}"
            out_path = os.path.join(output_dir, f"{split}{suffix}_metrics.json")

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"Saved evaluation metrics to: {out_path}")


if __name__ == "__main__":
    main()
