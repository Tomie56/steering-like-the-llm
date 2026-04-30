# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

import argparse
from ase.persona_vector_scripts import prepare_training_data_for_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-3.2-3B-Instruct")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    
    model_name = args.model_name
    gpu = args.gpu
    
    traits = ["evil", "sycophantic", "hallucinating", "apathetic", "humorous", "impolite", "optimistic"]

    for trait in traits:
        prepare_training_data_for_model(model_name, trait, gpu=gpu)

if __name__ == "__main__":
    main()