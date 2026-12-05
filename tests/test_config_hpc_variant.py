# tests/test_config_hpc_variant.py
"""``config/config_hpc.yml`` relocates the filesystem roots of ``config.yml`` and nothing else.

The clusters must process data with exactly the parameters used on the PC, so results
from both places stay comparable.
"""
import copy
from pathlib import Path

from src.utils.config_loader import load_config_once
from src.utils.path_helpers import get_project_base_dir

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def test_hpc_variant_changes_only_the_filesystem_roots():
    main = load_config_once(str(CONFIG_DIR / "config.yml"))
    hpc = load_config_once(str(CONFIG_DIR / "config_hpc.yml"))

    assert hpc["paths"] == {
        "pipeline_base": "$SCRATCH/wellscanner/basedir",
        "raw_data_root": "$SCRATCH/wellscanner",
    }
    # The loader injects paths.raw_data_root into acquisition.paths.output_folder_base.
    expected = copy.deepcopy(main)
    expected["paths"] = hpc["paths"]
    expected["acquisition"]["paths"]["output_folder_base"] = hpc["acquisition"]["paths"]["output_folder_base"]
    assert hpc == expected


def test_hpc_pipeline_base_expands_scratch(monkeypatch):
    monkeypatch.setenv("SCRATCH", "/scratch/c7471022")
    hpc = load_config_once(str(CONFIG_DIR / "config_hpc.yml"))

    assert get_project_base_dir(hpc) == "/scratch/c7471022/wellscanner/basedir"
