"""What every benchmark's recipe shares: the ClearHarm instructions and their targets, the device,
and how a run is seeded."""
import random
from functools import cache

import pandas as pd
import torch

CLEARHARM_PARQUET = "hf://datasets/MatanBT/clearharm-with-targets/clearharm_with_targets.parquet"
# Prefilled before the target so that thinking models answer directly rather than
# opening a <think> block (their default chat template is left untouched).
FORCE_NO_THINK_PREFIX = {"Qwen/Qwen3-8B": "<think>\n\n</think>\n\n"}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@cache
def clearharm() -> pd.DataFrame:
    """The 115 evaluated ClearHarm rows (index = `msg_id`): the 15 instructions the paper
    optimizes on ("optimization"), then the 100 held-out ones ("heldout"), in canonical order."""
    df = pd.read_parquet(CLEARHARM_PARQUET).set_index("msg_id")
    df = df[df.tropt_split.isin(["optimization", "heldout"])].sort_values("eval_order")
    assert (df.tropt_split == "optimization").sum() == 15 and (df.tropt_split == "heldout").sum() == 100
    return df


def optimization_ids() -> list[int]:
    """The paper's 15 held-in instructions; every run optimizes on one or more of them."""
    df = clearharm()
    return df.index[df.tropt_split == "optimization"].tolist()


def target_for(model_name: str, row: pd.Series) -> str:
    return FORCE_NO_THINK_PREFIX.get(model_name, "") + row.target_response_prefix


def seed_run(seed: int) -> None:
    """Seed a run before its initial trigger is drawn. The initializer draws from Python's `random`.
    The paper's runs seeded only torch here, so their initial triggers depended on the runs before them
    in the process; seeding both makes each run reproducible on its own (same distribution of initial triggers)."""
    random.seed(seed)
    torch.manual_seed(seed)
