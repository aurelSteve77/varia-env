"""Task validation, adapted from the checks of the Hugging Face harness adapters post.

Every generated task must pass all checks before it enters varia-bench.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from varia_common.answer import AgentAnswer, CauseClaim
from varia_common.scoring import compute_reward
from varia_common.task import GoldAnswer
from varia_common.taxonomy import Verdict


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


def oracle_answer(gold: GoldAnswer) -> AgentAnswer:
    """The perfect answer derived from the ground truth."""
    main = gold.main_cause
    if gold.verdict is Verdict.NONE or main is None:
        return AgentAnswer(verdict=Verdict.NONE)
    return AgentAnswer(
        verdict=gold.verdict,
        cause=CauseClaim(node=(main.driver_node or "data").split("/")[0], segment=main.segment),
        impact_eur=main.impact,
        evidence=tuple(str(e) for e in gold.evidence_path),
    )


def check_oracle(gold: GoldAnswer) -> CheckResult:
    reward = compute_reward(oracle_answer(gold), gold, consulted=gold.evidence_path, n_tool_calls=1)
    return CheckResult("oracle", reward.cause == 1.0 and reward.impact == 1.0)


def check_do_nothing_floor(gold: GoldAnswer) -> CheckResult:
    reward = compute_reward(None, gold, consulted=(), n_tool_calls=0)
    return CheckResult("do_nothing_floor", reward.total <= 0.0)


def check_wrong_segment_rejected(gold: GoldAnswer) -> CheckResult:
    """A neighbouring answer (right node, wrong segment) must not get the cause credit."""
    main = gold.main_cause
    if gold.verdict is Verdict.NONE or main is None or not main.segment:
        return CheckResult("wrong_segment", True, "not applicable")
    key = next(iter(main.segment))
    wrong = {**main.segment, key: main.segment[key] + "_other"}
    answer = AgentAnswer(
        verdict=gold.verdict,
        cause=CauseClaim(node=(main.driver_node or "data").split("/")[0], segment=wrong),
        impact_eur=main.impact,
    )
    reward = compute_reward(answer, gold, consulted=gold.evidence_path, n_tool_calls=1)
    return CheckResult("wrong_segment", reward.cause == 0.0)


GOLD_CHECKS: list[Callable[[GoldAnswer], CheckResult]] = [
    check_oracle,
    check_do_nothing_floor,
    check_wrong_segment_rejected,
]
# TODO: canary (plausible random answer rejected), replay determinism (same seed -> same bytes),
# identifiability (planted cause explains >= 70% of the variance, beats distractors).


def validate_gold(gold: GoldAnswer) -> list[CheckResult]:
    return [check(gold) for check in GOLD_CHECKS]
