"""Estimate smooth, calendar-aware sales at several levels, then reconcile item forecasts."""
import numpy as np
import pandas as pd

from improve import reconcile
from overnight_models import calendar_totals


def adjust_hierarchy(base, meta, past, calendar, settings, cache):
    levels = {
        "store": ["store_id"],
        "state_department": ["state_id", "dept_id"],
        "state_category": ["state_id", "cat_id"],
        "store_category": ["store_id", "cat_id"],
    }
    for level in settings["levels"]:
        keys = levels[level]
        cache_key = (past.shape[1], level, tuple(sorted(settings["calendar"].items())))
        if cache_key not in cache:
            codes, unique = pd.factorize(pd.MultiIndex.from_frame(meta[keys]), sort=True)
            nodes = unique.to_frame(index=False)
            nodes.columns = keys
            # Calendar effects are state specific, including the ten SNAP dates each month.
            state = nodes.store_id.str[:2] if "store_id" in nodes else nodes.state_id
            groups = pd.DataFrame({"store_id":state})
            totals = np.zeros((len(nodes),past.shape[1]))
            np.add.at(totals,codes,past)
            forecast = calendar_totals(totals,groups,calendar,settings["calendar"])
            cache[cache_key] = codes,forecast
            if len(cache) > 200:
                cache.pop(next(iter(cache)))
        codes,forecast = cache[cache_key]
        base = reconcile(base,codes,forecast,settings["weight"])
    return base
