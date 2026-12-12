"""The fixed 50-prompt transfer evaluation plus 16 failure-targeted formulas."""

import json

from . import coverage_eval_panel as coverage
from . import failure_data
from .gap_panel import _sha

COUNT = coverage.COUNT + failure_data.EVAL_COUNT
DRAWS = coverage.DRAWS
SEED = coverage.SEED
BATCH_SIZE = 8
DIGEST = "1465cc15dbaea8a3774ae2a5b7c12aa243012d31d00c5ce4248d92dcc40dea21"


def case(i):
    if not 0 <= i < COUNT:
        raise ValueError(i)
    if i < coverage.COUNT:
        return coverage.case(i)
    return {**failure_data.eval_case(i - coverage.COUNT), "id": i, "split": "target"}


def panel_sha():
    return _sha(json.dumps([case(i) for i in range(COUNT)], sort_keys=True))


def decoding():
    return {"do_sample": True, "temperature": 0.8, "top_k": 20, "top_p": 0.95,
            "max_new_tokens": 896, "num_return_sequences": DRAWS}
