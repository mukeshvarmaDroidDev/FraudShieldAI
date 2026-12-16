import numpy as np
import pandas as pd
import pytest

from src.data import (
    load_transactions,
    preprocess_transactions,
    split_dataset,
    validate_transactions,
)

@pytest.fixture
def synthetic_transactions()->