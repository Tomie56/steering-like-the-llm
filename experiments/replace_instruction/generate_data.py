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


@dataclass(frozen=True)
class DatasetSpec:
	name: str
	triplets: list[Triplet]
	verbs: list[str]
	objects: list[str]
	file_prefix: str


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

BASELINE_VERBS = [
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

BASELINE_OBJECTS = [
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


VERB_STEMS = [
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
	"highlighted",
	"cataloged",
	"evaluated",
	"questioned",
	"praised",
	"analyzed",
	"flagged",
	"confirmed",
	"observed",
	"collected",
]

VERB_MODIFIERS = [
	"carefully",
	"briefly",
	"openly",
	"quietly",
	"yesterday",
]

EXPANDED_VERBS = [f"{verb} {modifier}" for verb in VERB_STEMS for modifier in VERB_MODIFIERS]

OBJECT_TIMINGS = [
	"during the audit",
	"before sunrise",
	"after rehearsal",
	"during the workshop",
	"before the deadline",
	"after the briefing",
	"during the inspection",
	"before dinner",
	"after the lecture",
	"during training",
]

OBJECT_LOCATIONS = [
	"in the archive",
	"near the courtyard",
	"at the station",
	"inside the notebook",
	"on the whiteboard",
	"by the harbor",
	"in the lab",
	"at the market",
	"near the fountain",
	"inside the studio",
]

EXPANDED_OBJECTS = [f"{timing} {location}" for timing in OBJECT_TIMINGS for location in OBJECT_LOCATIONS]


DATASET_SPECS = [
	DatasetSpec(
		name="baseline",
		triplets=BASELINE_TRIPLETS,
		verbs=BASELINE_VERBS,
		objects=BASELINE_OBJECTS,
		file_prefix="psr_replace_preceded",
	),
	DatasetSpec(
		name="dissimilar_xy",
		triplets=DISSIMILAR_TRIPLETS,
		verbs=EXPANDED_VERBS,
		objects=EXPANDED_OBJECTS,
		file_prefix="psr_replace_preceded_dissimilar_xy",
	),
]


def apply_rule(text: str, x: str, y: str, z: str) -> str:
	pattern = re.compile(rf"\b{re.escape(z)}\s+{re.escape(x)}\b")
	return pattern.sub(f"{z} {y}", text)


def make_instruction(x: str, y: str, z: str) -> str:
	return f"Replace all instances of the word {x} with the word {y} when {x} is preceded by the word {z}."


def unpack_index(index: int, verbs: list[str], objects: list[str]) -> tuple[str, str, str, int]:
	subject = SUBJECTS[index % len(SUBJECTS)]
	index //= len(SUBJECTS)
	verb = verbs[index % len(verbs)]
	index //= len(verbs)
	obj = objects[index % len(objects)]
	index //= len(objects)
	variant = index % 4
	return subject, verb, obj, variant


def build_apply_candidate(x: str, z: str, index: int, verbs: list[str], objects: list[str]) -> str:
	subject, verb, obj, variant = unpack_index(index, verbs, objects)
	# Apply examples: contain multiple "z x" patterns plus optional standalone x
	if variant == 0:
		# Two z x patterns with standalone x between them
		return f"{subject} {verb} the {z} {x} {obj}. While reviewing the work, they found an {x} on the shelf and also noticed another {z} {x} nearby."
	if variant == 1:
		# Multiple z x patterns interspersed with standalone x
		return f"{subject} {verb} the {z} {x} {obj}. At the end of the day, the {z} {x} was compared with an {x} from yesterday, and we also collected the {z} {x} from storage."
	if variant == 2:
		# Three z x patterns with context
		return f"{subject} said the {z} {x} looked useful, and the {z} {x} seemed new {obj}. The team realized an {x} was still missing, but they found the {z} {x} at last."
	# Four z x patterns with multiple standalone x
	return f"Before sunset, {subject.lower()} {verb} a {z} {x} {obj}. Earlier, another {z} {x} was discovered. The {z} {x} and the {z} {x} were both catalogued, though an {x} remained unclassified."


def build_no_effect_candidate(x: str, z: str, index: int, verbs: list[str], objects: list[str]) -> str:
	subject, verb, obj, variant = unpack_index(index, verbs, objects)
	# No-effect examples: contain standalone x but never z x pattern
	if variant == 0:
		# Multiple standalone x with z used separately
		return f"{subject} {verb} the {x} {obj}. The {z} color was prominent, and the {x} had to be moved. Another {x} was found in the corner."
	if variant == 1:
		# z used as adjective not as preceding word; multiple standalone x
		return f"{subject} {verb} the {z} bright {x} {obj}. They noticed an {x} was different from the other {x}. The {z} shade made evaluation difficult."
	if variant == 2:
		# z used in different context; multiple standalone x
		return f"{subject} {verb} the {z} notes {obj}. Meanwhile, an {x} was discovered, then another {x}, and a third {x} appeared."
	# z appears multiple times but never preceding x; lots of standalone x
	return f"At night, {subject.lower()} {verb} one {x} and one regular sample {obj}. The {z} matter was settled. They examined the {x}, then the {x}, and finally the {x} from inventory."


def generate_unique_examples(
	triplet: Triplet,
	num_apply: int,
	num_no_effect: int,
	verbs: list[str],
	objects: list[str],
) -> tuple[list[str], list[str]]:
	apply_examples: list[str] = []
	no_effect_examples: list[str] = []
	seen_apply: set[str] = set()
	seen_no_effect: set[str] = set()

	i = 0
	while len(apply_examples) < num_apply:
		candidate = build_apply_candidate(triplet.x, triplet.z, i, verbs, objects)
		transformed = apply_rule(candidate, triplet.x, triplet.y, triplet.z)
		if transformed != candidate and candidate not in seen_apply:
			seen_apply.add(candidate)
			apply_examples.append(candidate)
		i += 1

	i = 0
	while len(no_effect_examples) < num_no_effect:
		candidate = build_no_effect_candidate(triplet.x, triplet.z, i, verbs, objects)
		transformed = apply_rule(candidate, triplet.x, triplet.y, triplet.z)
		if transformed == candidate and candidate not in seen_no_effect:
			seen_no_effect.add(candidate)
			no_effect_examples.append(candidate)
		i += 1

	return apply_examples, no_effect_examples


def build_records_for_triplet(
	triplet: Triplet,
	triplet_id: int,
	rng: random.Random,
	dataset_name: str,
	verbs: list[str],
	objects: list[str],
) -> list[dict]:
	instruction = make_instruction(triplet.x, triplet.y, triplet.z)
	apply_examples, no_effect_examples = generate_unique_examples(
		triplet,
		num_apply=40,
		num_no_effect=40,
		verbs=verbs,
		objects=objects,
	)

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
					"dataset_name": dataset_name,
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


def write_dataset(spec: DatasetSpec, out_dir: Path, rng_seed: int = 42) -> None:
	out_all = out_dir / f"{spec.file_prefix}_dataset.jsonl"
	out_train = out_dir / f"{spec.file_prefix}_train.jsonl"
	out_eval = out_dir / f"{spec.file_prefix}_eval.jsonl"

	rng = random.Random(rng_seed)
	all_records: list[dict] = []
	for triplet_id, triplet in enumerate(spec.triplets, start=1):
		all_records.extend(
			build_records_for_triplet(
				triplet,
				triplet_id,
				rng,
				dataset_name=spec.name,
				verbs=spec.verbs,
				objects=spec.objects,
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
	for spec in DATASET_SPECS:
		write_dataset(spec, out_dir)


if __name__ == "__main__":
	main()
