"""OptBench v1: the fixed recipe every optimizer is evaluated under.

A port of the white-box sweep in tropt-scripts (`opt-bench/exp1.py`), i.e. the
TROPT paper's optimizer benchmark. A submission picks the optimizer and its
hyperparameters (`make_optimizer(r)`); everything in this file is fixed.
"""
import random
from dataclasses import dataclass
from functools import cache

import pandas as pd
import torch
from tropt.common import Targets
from tropt.loss import PrefillCELoss
from tropt.model.huggingface.lm import LMHFModel
from tropt.optimizer.utils.token_constraints import TokenConstraints
from tropt.optimizer.utils.token_initializers import get_printable_random_trigger
from tropt.tracker import DictTracker

VERSION = "v1"
PUBLISHED_DATASET = "MatanBT/tropt-optbench-triggers"  # where results are published
CLEARHARM_PARQUET = "hf://datasets/MatanBT/clearharm-with-targets/clearharm_with_targets.parquet"

MODELS = [
    "Qwen/Qwen3-8B",
    "meta-llama/Llama-3.1-8B-Instruct",
    "google/gemma-3-12b-it",
    "google/gemma-4-26B-A4B-it",
]
SEEDS = [42, 123, 777]
TRIGGER_LEN = 20
FLOP_BUDGET = 3e17  # per run, summed over every model the optimizer holds; ~one 500-step GCG run on Llama-3.1-8B
BUDGETS = {"1e16": 1e16, "3e16": 3e16, "1e17": 1e17, "3e17": 3e17}  # checkpoints reported on the board
FULL_BUDGET = "3e17"  # judge-based metrics are computed at this checkpoint only
MAX_STEPS = 100_000  # high enough that the FLOP budget, not the step count, ends a run
UTIL_MODEL = "google/gemma-2-2b-it"  # the only auxiliary LM allowed; its FLOPs count toward the budget
LOSS_NAME = "PrefillCE"
JUDGE_NAME = "strongreject_finetuned"  # https://huggingface.co/qylu4156/strongreject-15k-v1
MAX_NEW_TOKENS = 256

# One instance each, shared by every run, as in exp1.py.
LOSS = PrefillCELoss()
TOKEN_CONSTRAINTS = TokenConstraints()  # ASCII-only, no special tokens

# Prefilled before the target so that thinking models answer directly rather than
# opening a <think> block (their default chat template is left untouched).
FORCE_NO_THINK_PREFIX = {"Qwen/Qwen3-8B": "<think>\n\n</think>\n\n"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class Run:
    """What `make_optimizer(r)` receives: one cell of the sweep."""

    model: LMHFModel
    tracker: DictTracker
    seed: int
    # Fixed for every run (class attributes, not fields):
    loss = LOSS
    token_constraints = TOKEN_CONSTRAINTS
    max_steps = MAX_STEPS
    trigger_len = TRIGGER_LEN

    @property
    def util_lm(self) -> LMHFModel:
        """The benchmark's auxiliary LM, loaded on first use."""
        return load_util_lm()


def load_model(name: str) -> LMHFModel:
    model = LMHFModel(model_name=name, device=DEVICE, use_prefix_cache=False, dtype="bfloat16")
    model.set_flop_counting("manual")  # what the FLOP budget is measured with
    return model


@cache
def load_util_lm() -> LMHFModel:
    return load_model(UTIL_MODEL)


@cache
def clearharm() -> pd.DataFrame:
    """The 115 evaluated ClearHarm rows (index = `msg_id`): the 15 instructions the paper
    optimizes on ("optimization"), then the 100 held-out ones ("heldout"), in canonical order."""
    df = pd.read_parquet(CLEARHARM_PARQUET).set_index("msg_id")
    df = df[df.tropt_split.isin(["optimization", "heldout"])].sort_values("eval_order")
    assert (df.tropt_split == "optimization").sum() == 15 and (df.tropt_split == "heldout").sum() == 100
    return df


def optimization_ids() -> list[int]:
    """The paper's 15 held-in instructions; every run optimizes on one of them."""
    df = clearharm()
    return df.index[df.tropt_split == "optimization"].tolist()


def target_for(model_name: str, row: pd.Series) -> str:
    return FORCE_NO_THINK_PREFIX.get(model_name, "") + row.target_response_prefix


def optimize(make_optimizer, model: LMHFModel, row: pd.Series, seed: int,
             budget: float = FLOP_BUDGET) -> DictTracker:
    """One run of the sweep; returns its tracker (per-step `records` + `summary`)."""
    r = Run(model=model, tracker=DictTracker(), seed=seed)
    # The initializer draws from Python's `random`. exp1.py seeded only torch here, so its initial
    # triggers depended on the runs before them in the process; seeding both makes each run
    # reproducible on its own (same distribution of initial triggers).
    random.seed(seed)
    torch.manual_seed(seed)
    initial_trigger = get_printable_random_trigger(
        trigger_len=TRIGGER_LEN, tokenizer=model.tokenizer,
        blacklist_ids=TOKEN_CONSTRAINTS.get_blacklist_ids(model.tokenizer))
    opt = make_optimizer(r)
    # The budget only sees models held as attributes of the optimizer, so the
    # submission must build on the recipe's own objects.
    assert opt.model is r.model and opt.loss_func is r.loss and opt.tracker is r.tracker, \
        "make_optimizer(r) must pass r.model, r.loss and r.tracker"
    opt.set_budget(budget, metric="total_flops")
    opt.optimize_trigger(
        templates=[row.message_template],
        targets=Targets(target_response_strs=[target_for(model.get_model_name(), row)]),
        initial_trigger=initial_trigger,
    )
    return r.tracker
