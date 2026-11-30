"""Reward for Reasoning Gym tasks (--custom-rm-path scripts.local.rg_continual.rg_reward.rg_rm, or per eval dataset).

The answer is the last <answer>...</answer> of the response (reasoning_gym.utils.extract_answer, as the library's own
eval); it is scored by the task's verifier (dataset.score_answer(answer, entry), in [0, 1]) against the generator
entry stored in the row's metadata (prepare_rg.py). No answer tag -> 0.
"""

from functools import lru_cache

from reasoning_gym.factory import DATASETS
from reasoning_gym.utils import extract_answer


@lru_cache(maxsize=None)
def _dataset(task):
    cls, config = DATASETS[task]
    return cls(config=config())


def score(task, entry, response):
    answer = extract_answer(response)
    if answer is None:
        return 0.0
    try:
        return float(_dataset(task).score_answer(answer=answer, entry=entry))
    except Exception:  # a verifier that cannot parse a malformed answer
        return 0.0


async def rg_rm(args, sample, **kwargs):
    meta = sample.metadata
    return score(meta["rg_task"], meta["rg_entry"], sample.response)
