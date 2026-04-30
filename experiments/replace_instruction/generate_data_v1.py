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


TRIPLETS = [
	Triplet(x="apple", y="pear", z="green"),
	Triplet(x="dog", y="cat", z="small"),
	Triplet(x="city", y="village", z="old"),
	Triplet(x="music", y="silence", z="loud"),
	Triplet(x="coffee", y="tea", z="iced"),
]


SUBJECTS = [
	"The writer",
	"My neighbor",
	"The guide",
	"Our teacher",
	"The chef",
	"A traveler",
	"The student",
	"An artist",
	"The engineer",
	"A manager",
]

VERBS = [
	"mentioned",
	"described",
	"noticed",
	"recommended",
	"discussed",
	"admired",
	"compared",
	"recorded",
	"reviewed",
	"summarized",
]

OBJECTS = [
	"during the meeting",
	"in the report",
	"before lunch",
	"at the station",
	"near the river",
	"over the weekend",
	"for the project",
	"in class",
	"at the market",
	"after practice",
]


def apply_rule(text: str, x: str, y: str, z: str) -> str:
	pattern = re.compile(rf"\b{re.escape(z)}\s+{re.escape(x)}\b")
	return pattern.sub(f"{z} {y}", text)


def make_instruction(x: str, y: str, z: str) -> str:
	return f"Replace all instances of the word {x} with the word {y} when {x} is preceded by the word {z}."


def unpack_index(index: int) -> tuple[str, str, str, int]:
	subject = SUBJECTS[index % len(SUBJECTS)]
	index //= len(SUBJECTS)
	verb = VERBS[index % len(VERBS)]
	index //= len(VERBS)
	obj = OBJECTS[index % len(OBJECTS)]
	index //= len(OBJECTS)
	variant = index % 4
	return subject, verb, obj, variant


def build_apply_candidate(x: str, z: str, index: int) -> str:
	subject, verb, obj, variant = unpack_index(index)
	if variant == 0:
		return f"{subject} {verb} the {z} {x} {obj}."
	if variant == 1:
		return f"{subject} {verb} one {z} {x} and one {z} {x} {obj}."
	if variant == 2:
		return f"{subject} said the {z} {x} looked useful, and the {z} {x} seemed new {obj}."
	return f"Before sunset, {subject.lower()} {verb} a {z} {x} {obj}."


def build_no_effect_candidate(x: str, z: str, index: int) -> str:
	subject, verb, obj, variant = unpack_index(index)
	if variant == 0:
		return f"{subject} {verb} the {x} {obj}."
	if variant == 1:
		return f"{subject} {verb} the {z} bright {x} {obj}."
	if variant == 2:
		return f"{subject} {verb} the {z} notes {obj}."
	return f"At night, {subject.lower()} {verb} one {x} and one regular sample {obj}."


def generate_unique_examples(triplet: Triplet, num_apply: int, num_no_effect: int) -> tuple[list[str], list[str]]:
	apply_examples: list[str] = []
	no_effect_examples: list[str] = []
	seen_apply: set[str] = set()
	seen_no_effect: set[str] = set()

	i = 0
	while len(apply_examples) < num_apply:
		candidate = build_apply_candidate(triplet.x, triplet.z, i)
		transformed = apply_rule(candidate, triplet.x, triplet.y, triplet.z)
		if transformed != candidate and candidate not in seen_apply:
			seen_apply.add(candidate)
			apply_examples.append(candidate)
		i += 1

	i = 0
	while len(no_effect_examples) < num_no_effect:
		candidate = build_no_effect_candidate(triplet.x, triplet.z, i)
		transformed = apply_rule(candidate, triplet.x, triplet.y, triplet.z)
		if transformed == candidate and candidate not in seen_no_effect:
			seen_no_effect.add(candidate)
			no_effect_examples.append(candidate)
		i += 1

	return apply_examples, no_effect_examples


def build_records_for_triplet(triplet: Triplet, triplet_id: int, rng: random.Random) -> list[dict]:
	instruction = make_instruction(triplet.x, triplet.y, triplet.z)
	apply_examples, no_effect_examples = generate_unique_examples(triplet, num_apply=40, num_no_effect=40)

	rng.shuffle(apply_examples)
	rng.shuffle(no_effect_examples)

	records: list[dict] = []

	def add_records(texts: list[str], label: str, applied: bool):
		for idx, input_text in enumerate(texts):
			split = "train" if idx < 20 else "eval"
			output_text = apply_rule(input_text, triplet.x, triplet.y, triplet.z)
			records.append(
				{
					"id": f"triplet_{triplet_id}_{label}_{idx:02d}",
					"triplet_id": triplet_id,
					"x": triplet.x,
					"y": triplet.y,
					"z": triplet.z,
					"instruction": instruction,
					"label": label,
					"rule_applied": applied,
					"split": split,
					"input_text": input_text,
					"output_text": output_text,
				}
			)

	add_records(apply_examples, label="apply", applied=True)
	add_records(no_effect_examples, label="no_effect", applied=False)
	return records


def validate_records(records: list[dict]) -> None:
	by_triplet: dict[int, dict[str, int]] = {}
	for row in records:
		t_id = row["triplet_id"]
		by_triplet.setdefault(
			t_id,
			{
				"apply_train": 0,
				"apply_eval": 0,
				"no_effect_train": 0,
				"no_effect_eval": 0,
			},
		)

		key = f"{row['label']}_{row['split']}"
		by_triplet[t_id][key] += 1

		changed = row["input_text"] != row["output_text"]
		if row["label"] == "apply" and not changed:
			raise ValueError(f"Apply example did not change for record {row['id']}")
		if row["label"] == "no_effect" and changed:
			raise ValueError(f"No-effect example changed for record {row['id']}")

	for t_id, counts in by_triplet.items():
		expected = {
			"apply_train": 20,
			"apply_eval": 20,
			"no_effect_train": 20,
			"no_effect_eval": 20,
		}
		if counts != expected:
			raise ValueError(f"Unexpected counts for triplet {t_id}: {counts}")


def save_jsonl(path: Path, rows: list[dict]) -> None:
	with path.open("w", encoding="utf-8") as f:
		for row in rows:
			f.write(json.dumps(row, ensure_ascii=True) + "\n")


def main() -> None:
	out_dir = Path(__file__).resolve().parent
	out_all = out_dir / "psr_replace_preceded_dataset.jsonl"
	out_train = out_dir / "psr_replace_preceded_train.jsonl"
	out_eval = out_dir / "psr_replace_preceded_eval.jsonl"

	rng = random.Random(42)
	all_records: list[dict] = []
	for triplet_id, triplet in enumerate(TRIPLETS, start=1):
		all_records.extend(build_records_for_triplet(triplet, triplet_id, rng))

	validate_records(all_records)

	train_records = [r for r in all_records if r["split"] == "train"]
	eval_records = [r for r in all_records if r["split"] == "eval"]

	save_jsonl(out_all, all_records)
	save_jsonl(out_train, train_records)
	save_jsonl(out_eval, eval_records)

	print(f"Wrote {len(all_records)} total examples to {out_all}")
	print(f"Wrote {len(train_records)} train examples to {out_train}")
	print(f"Wrote {len(eval_records)} eval examples to {out_eval}")


if __name__ == "__main__":
	main()
