#!/usr/bin/env python3
"""Read the public LFM3 configs and statically identify the text attention class."""

import argparse
import ast
from collections import Counter
import json
import re
import sys
from urllib.request import urlopen


HUB = "https://huggingface.co"
MODELS = ("LiquidAI/LFM3-1.7B", "LiquidAI/LFM3-VL-2B", "LiquidAI/d1-2B")
ATTENTION_TYPES = {"full_attention", "sliding_attention"}
TEXT_SOURCE = "modeling_lfm3.py"

CONFIG_FIELDS = (
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "sliding_window",
    "conv_L_cache",
    "max_position_embeddings",
    "rope_parameters",
)


def fetch_text(url: str) -> str:
    with urlopen(url, timeout=30) as response:
        return response.read().decode("utf-8")


def attention_class(source: str) -> tuple[str, int]:
    """Find the class constructed for self.self_attn in Liquid's text layers."""
    module = ast.parse(source, filename=TEXT_SOURCE)
    declared = {node.name for node in module.body if isinstance(node, ast.ClassDef)}
    assignments = {}
    for node in ast.walk(module):
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        if not isinstance(node.value, ast.Call) or not isinstance(node.value.func, ast.Name):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for target in targets:
            if (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == "self"
                and target.attr == "self_attn"
            ):
                assignments.setdefault(node.value.func.id, node.lineno)

    if len(assignments) != 1 or not assignments.keys() <= declared:
        raise ValueError(f"Could not identify one locally defined self_attn class: {assignments}")
    return next(iter(assignments.items()))


def describe(config: dict, attention: str) -> list[str]:
    text_config = config.get("text_config", config)
    layers = text_config["layer_types"]
    if len(layers) != text_config["num_hidden_layers"]:
        raise ValueError("layer_types length differs from num_hidden_layers")
    unknown = set(layers) - ATTENTION_TYPES - {"conv"}
    if unknown:
        raise ValueError(f"Unexpected text layer types: {', '.join(sorted(unknown))}")

    lines = [
        f"model_type = {config.get('model_type')}",
        f"text model_type = {text_config.get('model_type')}",
        f"architectures = {json.dumps(config.get('architectures'))}",
        f"auto_map = {json.dumps(config.get('auto_map'), sort_keys=True)}",
    ]
    for field in CONFIG_FIELDS:
        lines.append(f"{field} = {json.dumps(text_config[field], sort_keys=True)}")
    counts = Counter(layers)
    lines.append(f"layer counts = {json.dumps(counts, sort_keys=True)}")
    lines.append("layer index  layer type          text attention class")
    for index, kind in enumerate(layers):
        name = attention if kind in ATTENTION_TYPES else "-"
        lines.append(f"{index:>11}  {kind:<18}  {name}")
    return lines


def inspect_model(model_id: str, revision: str) -> list[str]:
    metadata = json.loads(fetch_text(f"{HUB}/api/models/{model_id}/revision/{revision}"))
    commit = metadata["sha"]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(f"Hub returned an invalid commit SHA: {commit!r}")
    snapshot = f"{HUB}/{model_id}/resolve/{commit}"
    config = json.loads(fetch_text(f"{snapshot}/config.json"))
    name, line = attention_class(fetch_text(f"{snapshot}/{TEXT_SOURCE}"))
    return [
        f"=== {model_id} @ {commit} ===",
        f"text attention source = {TEXT_SOURCE}:{line} (static inspection)",
        *describe(config, name),
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, action="append", help="Probe one model; repeat as needed.")
    parser.add_argument("--revision", default="main", help="Branch, tag, or commit. Defaults to main.")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", args.revision):
        parser.error("--revision must contain only letters, digits, dots, underscores, or hyphens")

    failed = False
    for model_id in args.model or MODELS:
        try:
            print("\n".join(inspect_model(model_id, args.revision)), flush=True)
        except (OSError, KeyError, TypeError, ValueError, SyntaxError) as error:
            print(f"{model_id}: probe failed: {error}", file=sys.stderr)
            failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
