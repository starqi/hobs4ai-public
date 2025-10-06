import traceback
from collections.abc import Coroutine
import sys
from pandas import DataFrame
import random
import math
from typing import Callable, TypeVar, Any
import datetime
import functools
import torch

# Note on exception handling here, e.g. invalid argument, these are considered unexpected exceptions,
# do not happen in normal operation, and fails the nearest Discord bot level exception catcher (or equivalent in "web" mode)

# Not some universal URL regex 
# Handles http and www, and when glued together accidentally
# And works with findall() -- first group cannot capture
SOME_URL_REGEX = r'(?:https?://|www\.)[^\s]+?(?=http|www\.|\s|$)'

def standard_now() -> datetime.datetime:
    # Only work with local datetimes implicit zone UTC, everywhere
    return datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)

def fatal(msg: str) -> Exception:
    print(msg, file=sys.stderr)
    sys.exit(1)

_device_name: str | None = None

def get_device_name() -> str:
    global _device_name
    if _device_name is None:
        _device_name = 'cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu')
    return _device_name

Q = TypeVar('Q')
def swallow_exceptions(default_val: Q):  # pyright: ignore[reportInvalidTypeVarUse]
    def dec(func: Callable[..., Coroutine[Any, Any, Q]]) -> Callable[..., Coroutine[Any, Any, Q]]:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Q:
            try:
                return await func(*args, **kwargs)
            except Exception as e:
                print(f"Error in {func.__name__}: {e}")
                traceback.print_exc()
                return default_val
        return wrapper
    return dec

T = TypeVar('T')
def chunk(l: list[T], chunk_size: int) -> list[list[T]]:
    if chunk_size <= 0:
        raise Exception('chunk_size must be > 0')
    result = []
    result_size = math.ceil(len(l) / chunk_size)
    for i in range(result_size):
        start = i * chunk_size
        result.append(l[start:start + chunk_size])
    return result

P = TypeVar('P')
def brute_force_top_k(items: list[tuple[P, float]], k: int) -> list[tuple[P, float]]:
    """Top K in the structure of getting the maximum"""
    if k <= 0: 
        raise Exception('k must be > 0')
    top: list[tuple[P, float]] = []
    for item, item_score in items:
        if len(top) <= 0:
            top.append((item, item_score))
        else:
            index_to_insert = -1
            for i, (_, existing_top_score) in enumerate(top):
                if item_score > existing_top_score:
                    index_to_insert = i
                    break
            if index_to_insert >= 0:
                top.insert(index_to_insert, (item, item_score))
                top = top[:k]
            elif len(top) < k:
                top.append((item, item_score))
    return top

def pick_random_output_proportionally(
    df: DataFrame, min_score: float = 0.20, col_name: str = '_my_hybrid_score') -> tuple[float, str] | None: 

    if min_score <= 0.0:
        raise RuntimeError('Invalid negative min_score')
    relevant_rows: list[tuple[float, str]] = [(r, row['text']) 
                     for _, row in df.iterrows()
                     if (r := float(row[col_name])) > min_score]
    #print('DEBUG [Rows after Min Score]', min_score, relevant_rows)
    if len(relevant_rows) <= 0:
        return None

    scores = [s for s, _ in relevant_rows]
    score_sum = sum(scores)
    scores_fraction = [s / score_sum for s in scores]

    k = 0.0
    for i, s in enumerate(scores_fraction):
        k += s
        scores_fraction[i] = k

    r = random.random()
    for i, s in enumerate(scores_fraction):
        if s > r:
            return relevant_rows[i]
    return relevant_rows[-1]
