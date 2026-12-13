"""Curriculum presets for the difficulty knobs defined in varia-common."""

from __future__ import annotations

from varia_common.task import Difficulty

CURRICULUM: dict[str, Difficulty] = {
    "level_1": Difficulty(n_tables=10, name_obfuscation=0, n_causes=1, n_distractors=0),
    "level_2": Difficulty(n_tables=50, name_obfuscation=1, n_causes=1, n_distractors=2),
    "level_3": Difficulty(n_tables=200, name_obfuscation=2, n_causes=2, n_distractors=3),
    "large": Difficulty(n_tables=500, name_obfuscation=3, n_causes=2, n_distractors=5),
}
"""Promote to the next level when the policy solves more than 60% of the current one."""

PROMOTION_THRESHOLD = 0.60
