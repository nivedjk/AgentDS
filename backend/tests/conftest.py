"""Suite-wide test isolation.

Every test gets its own throwaway data directory. Without this, any test that
forgot its own ``AGENTDS_DATA_DIR`` fixture wrote into the real
``data/uploads`` - test_pipeline_progress.py left 48 ``sample*.csv`` uploads
cluttering the app's dataset picker. Test files that set the variable
themselves still win (their monkeypatch runs after this one).
"""

import pytest


@pytest.fixture(autouse=True)
def _isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("AGENTDS_DATA_DIR", str(tmp_path / "agentds-data"))
