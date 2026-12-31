from pathlib import Path
import pandas as pd
import pytest

from src.features import haversine_km, FEATURE_COLS, FORBIDDEN_COLS

CLEAN_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "data" / "processed" / "orders_clean.csv"
)


def test_haversine_known_distance():
    # São Paulo (-23.55, -46.63) to Rio de Janeiro (-22.90, -43.17) is ~361 km
    sp_to_rio = haversine_km(-23.55, -46.63, -22.90, -43.17)
    assert 350 <= sp_to_rio <= 370

    # Same point should return 0 km
    assert haversine_km(-23.55, -46.63, -23.55, -46.63) == pytest.approx(0.0, abs=1e-6)


def test_no_duplicate_order_ids():
    # Because data/processed/ is in .gitignore, skip cleanly if someone clones without the CSV
    if not CLEAN_DATA_PATH.exists():
        pytest.skip("orders_clean.csv not found locally")

    order_ids = pd.read_csv(CLEAN_DATA_PATH, usecols=["order_id"])["order_id"]
    assert order_ids.notna().all()
    assert order_ids.is_unique


def test_no_leakage_or_id_features():
    leaked = set(FEATURE_COLS).intersection(FORBIDDEN_COLS)
    assert not leaked, f"Forbidden columns found in FEATURE_COLS: {sorted(leaked)}"
