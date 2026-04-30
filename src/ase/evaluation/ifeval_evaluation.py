# Copyright 2026 Nokia
# Licensed under the BSD 3-Clause License.
# SPDX-License-Identifier: BSD-3-Clause

from ase.data.data_config import IF_EVAL_REPO
import sys
sys.path.append(str(IF_EVAL_REPO.parent))

from instruction_following_eval.evaluation_lib import test_instruction_following_loose