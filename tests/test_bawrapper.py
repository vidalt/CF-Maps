from __future__ import annotations

from pathlib import Path

import pytest

from cfmaps.utils._BAWrapper import BATreesAPI


@pytest.fixture(autouse=True)
def isolate_output_naming_from_compiled_binary(monkeypatch):
    # These tests exercise file naming only. Native execution is covered by
    # test_obj7_binary_grid, which builds its own executable from source.
    monkeypatch.setattr(BATreesAPI, "_ensure_executable", lambda self: self.executable)


def _get_ba_repo_dir() -> Path:
    return Path(__file__).resolve().parents[1] / "cfmaps" / "utils"


def test_bawrapper_keeps_legacy_output_prefix_by_default() -> None:
    api = BATreesAPI(
        repo_dir=_get_ba_repo_dir(),
        experiment_number=1,
        objective=4,
        auto_build=False,
    )
    assert api.get_output_prefix_name("Seeds", 7) == "Seeds.BA7"


def test_bawrapper_can_isolate_objective_specific_outputs() -> None:
    api = BATreesAPI(
        repo_dir=_get_ba_repo_dir(),
        experiment_number=1,
        objective=4,
        auto_build=False,
        include_objective_in_output_name=True,
    )
    assert api.get_output_prefix_name("Seeds", 7) == "Seeds.BA_obj4_7"
    assert api.get_output_prefix_name("Seeds", 7, objective=5) == "Seeds.BA_obj5_7"


def test_bawrapper_uses_config_resource_id_for_new_outputs() -> None:
    api = BATreesAPI(
        repo_dir=_get_ba_repo_dir(),
        experiment_number=1,
        resource_id="E5_D2_S1",
        objective=4,
        auto_build=False,
    )
    assert api.get_output_prefix_name("Seeds", 7) == "Seeds.E5_D2_S1"


def test_bawrapper_can_isolate_objective_specific_config_outputs() -> None:
    api = BATreesAPI(
        repo_dir=_get_ba_repo_dir(),
        experiment_number=1,
        resource_id="E5_D2_S1",
        objective=4,
        auto_build=False,
        include_objective_in_output_name=True,
    )
    assert api.get_output_prefix_name("Seeds", 7) == "Seeds.obj4_E5_D2_S1"
    assert api.get_output_prefix_name("Seeds", 7, objective=5) == "Seeds.obj5_E5_D2_S1"
