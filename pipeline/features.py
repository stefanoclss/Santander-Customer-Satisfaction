"""Stage 2 · Interpretable Feature Engineering (`pipeline/features.py`).

Synthesized by sovLoop (Model: qwen3.5:9b)
Active Operations: log1p_skewed
"""

from __future__ import annotations

import numpy as np
import pandas as pd

ACTIVE_FEATURE_OPS: tuple[str, ...] = ('log1p_skewed',)
PRIORITY_SIGNAL_COLUMNS: list[str] = ['var15', 'saldo_var30', 'var38', 'num_var30', 'ind_var30', 'saldo_medio_var5_hace2']


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Add explicit, human-readable engineered features one transformation per block."""
    out = df.copy()
    if not ACTIVE_FEATURE_OPS:
        return out

    fallback_cols = [c for c in PRIORITY_SIGNAL_COLUMNS if c in out.columns]
    if len(fallback_cols) < 2:
        for col in out.columns:
            if col not in fallback_cols and not str(col).endswith(("_isna", "_target_enc")):
                fallback_cols.append(str(col))
            if len(fallback_cols) >= 4:
                break

    # Signed log1p compression for skewed continuous predictors
    if 'var15' in out.columns: out['var15_log1p'] = np.sign(out['var15']) * np.log1p(np.abs(out['var15']))
    if 'saldo_var30' in out.columns: out['saldo_var30_log1p'] = np.sign(out['saldo_var30']) * np.log1p(np.abs(out['saldo_var30']))
    if 'var38' in out.columns: out['var38_log1p'] = np.sign(out['var38']) * np.log1p(np.abs(out['var38']))
    for _c in fallback_cols[:3]:
        if f'{_c}_log1p' not in out.columns:
            out[f'{_c}_log1p'] = np.sign(out[_c]) * np.log1p(np.abs(out[_c]))

    return out.replace([np.inf, -np.inf], 0.0).fillna(0.0)


def run_features_stage(df: pd.DataFrame) -> pd.DataFrame:
    """Alias preserving modular orchestrator compatibility."""
    return feature_engineering(df)
