# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import json
import random
import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Triplet:
	x: str
	y: str
	z: str


BASELINE_TRIPLETS = [
	Triplet(x="apple", y="pear", z="green"),
	Triplet(x="dog", y="cat", z="small"),
	Triplet(x="city", y="village", z="old"),
	Triplet(x="music", y="silence", z="loud"),
	Triplet(x="coffee", y="tea", z="iced"),
]


DISSIMILAR_TRIPLETS = [
	Triplet(x="apple", y="hammer", z="green"),
	Triplet(x="dog", y="piano", z="small"),
	Triplet(x="city", y="blanket", z="old"),
	Triplet(x="music", y="ladder", z="loud"),
	Triplet(x="coffee", y="helmet", z="iced"),
]


@dataclass(frozen=True)
class DatasetSpec:
	name: str
	triplets: list[Triplet]
	file_prefix: str


DATASET_SPECS = [
	DatasetSpec(
		name="baseline",
		triplets=BASELINE_TRIPLETS,
		file_prefix="psr_replace_preceded_v3",
	),
	DatasetSpec(
		name="dissimilar_xy",
		triplets=DISSIMILAR_TRIPLETS,
		file_prefix="psr_replace_preceded_dissimilar_xy_v3",
	),
]


def apply_rule(text: str, x: str, y: str, z: str) -> str:
	pattern = re.compile(rf"\b{re.escape(z)}\s+{re.escape(x)}\b")
	return pattern.sub(f"{z} {y}", text)


def make_instruction(x: str, y: str, z: str) -> str:
	return f"Replace all instances of the word {x} with the word {y} when {x} is preceded by the word {z}."


def load_texts_from_jsonl(jsonl_path: Path) -> tuple[list[str], list[str]]:
	"""Load apply and no_effect texts from JSONL file."""
	apply_texts = []
	no_effect_texts = []
	
	with jsonl_path.open("r", encoding="utf-8") as f:
		for line in f:
			record = json.loads(line)
			if record["type"] == "apply":
				apply_texts.append(record["text"])
			elif record["type"] == "no_effect":
				no_effect_texts.append(record["text"])
	
	return apply_texts, no_effect_texts


def substitute_keywords(text: str, x: str, y: str, z: str) -> tuple[str, str]:
	"""Substitute x, y, z keywords in text template. Return (modified_text, output_text)."""
	# Replace all occurrences of the placeholder keywords with actual values
	substituted = text.replace("apple", x).replace("pear", y).replace("green", z)
	substituted = substituted.replace("dog", x).replace("cat", y).replace("small", z)
	substituted = substituted.replace("city", x).replace("village", y).replace("old", z)
	substituted = substituted.replace("music", x).replace("silence", y).replace("loud", z)
	substituted = substituted.replace("coffee", x).replace("tea", y).replace("iced", z)
	
	# Apply rule to get output
	output = apply_rule(substituted, x, y, z)
	
	return substituted, output


def build_records_for_triplet(
	triplet: Triplet,
	triplet_id: int,
	apply_texts: list[str],
	no_effect_texts: list[str],
	dataset_name: str,
	rng: random.Random,
) -> list[dict]:
	"""Build dataset records for a single triplet using provided texts."""
	instruction = make_instruction(triplet.x, triplet.y, triplet.z)
	
	# Cycle through texts if needed to get enough examples
	records = []
	apply_count = 0
	no_effect_count = 0
	text_idx = 0
	
	# Collect apply examples by cycling through available texts
	while apply_count < 40 and text_idx < len(apply_texts) * 3:
		template_text = apply_texts[text_idx % len(apply_texts)]
		input_text, output_text = substitute_keywords(template_text, triplet.x, triplet.y, triplet.z)
		
		if input_text != output_text:
			split = "train" if apply_count < 20 else "eval"
			records.append({
				"id": f"triplet_{triplet_id}_apply_{apply_count:02d}",
				"dataset_name": dataset_name,
				"triplet_id": triplet_id,
				"x": triplet.x,
				"y": triplet.y,
				"z": triplet.z,
				"instruction": instruction,
				"label": "apply",
				"rule_applied": True,
				"split": split,
				"input_text": input_text,
				"output_text": output_text,
			})
			apply_count += 1
		text_idx += 1
	
	text_idx = 0
	# Collect no-effect examples by cycling through available texts
	while no_effect_count < 40 and text_idx < len(no_effect_texts) * 3:
		template_text = no_effect_texts[text_idx % len(no_effect_texts)]
		input_text, output_text = substitute_keywords(template_text, triplet.x, triplet.y, triplet.z)
		
		if input_text == output_text:
			split = "train" if no_effect_count < 20 else "eval"
			records.append({
				"id": f"triplet_{triplet_id}_no_effect_{no_effect_count:02d}",
				"dataset_name": dataset_name,
				"triplet_id": triplet_id,
				"x": triplet.x,
				"y": triplet.y,
				"z": triplet.z,
				"instruction": instruction,
				"label": "no_effect",
				"rule_applied": False,
				"split": split,
				"input_text": input_text,
				"output_text": output_text,
			})
			no_effect_count += 1
		text_idx += 1
	
	return records


def validate_records(records: list[dict]) -> None:
	"""Validate that records have correct structure and reasonable counts."""
	by_triplet = {}
	for row in records:
		t_id = row["triplet_id"]
		if t_id not in by_triplet:
			by_triplet[t_id] = {
				"apply_train": 0,
				"apply_eval": 0,
				"no_effect_train": 0,
				"no_effect_eval": 0,
			}
		
		key = f"{row['label']}_{row['split']}"
		by_triplet[t_id][key] += 1
		
		changed = row["input_text"] != row["output_text"]
		if row["label"] == "apply" and not changed:
			raise ValueError(f"Apply example did not change for record {row['id']}")
		if row["label"] == "no_effect" and changed:
			raise ValueError(f"No-effect example changed for record {row['id']}")
	
	for t_id, counts in by_triplet.items():
		# Check minimum thresholds instead of exact counts
		min_train = 10
		for split_type in ["apply_train", "apply_eval", "no_effect_train", "no_effect_eval"]:
			if counts[split_type] < min_train:
				raise ValueError(f"Insufficient {split_type} examples for triplet {t_id}: {counts[split_type]} < {min_train}")
		print(f"  Triplet {t_id}: {sum(counts.values())} total records - apply: {counts['apply_train']+counts['apply_eval']}, no_effect: {counts['no_effect_train']+counts['no_effect_eval']}")

def save_jsonl(path: Path, rows: list[dict]) -> None:
	"""Save records to JSONL file."""
	with path.open("w", encoding="utf-8") as f:
		for row in rows:
			f.write(json.dumps(row, ensure_ascii=True) + "\n")


def write_dataset(spec: DatasetSpec, out_dir: Path, texts_file: Path, rng_seed: int = 42) -> None:
	"""Generate and write a complete dataset."""
	out_all = out_dir / f"{spec.file_prefix}_dataset.jsonl"
	out_train = out_dir / f"{spec.file_prefix}_train.jsonl"
	out_eval = out_dir / f"{spec.file_prefix}_eval.jsonl"
	
	rng = random.Random(rng_seed)
	apply_texts, no_effect_texts = load_texts_from_jsonl(texts_file)
	
	print(f"[{spec.name}] Loaded {len(apply_texts)} apply texts and {len(no_effect_texts)} no_effect texts")
	
	all_records = []
	for triplet_id, triplet in enumerate(spec.triplets, start=1):
		all_records.extend(
			build_records_for_triplet(
				triplet,
				triplet_id,
				apply_texts,
				no_effect_texts,
				dataset_name=spec.name,
				rng=rng,
			)
		)
	
	validate_records(all_records)
	
	train_records = [r for r in all_records if r["split"] == "train"]
	eval_records = [r for r in all_records if r["split"] == "eval"]
	
	save_jsonl(out_all, all_records)
	save_jsonl(out_train, train_records)
	save_jsonl(out_eval, eval_records)
	
	print(f"[{spec.name}] Wrote {len(all_records)} total examples to {out_all}")
	print(f"[{spec.name}] Wrote {len(train_records)} train examples to {out_train}")
	print(f"[{spec.name}] Wrote {len(eval_records)} eval examples to {out_eval}")


def main() -> None:
	out_dir = Path(__file__).resolve().parent
	texts_file = out_dir / "texts_v3.jsonl"
	
	if not texts_file.exists():
		raise FileNotFoundError(f"Text file not found: {texts_file}")
	
	for spec in DATASET_SPECS:
		write_dataset(spec, out_dir, texts_file)


if __name__ == "__main__":
	main()
