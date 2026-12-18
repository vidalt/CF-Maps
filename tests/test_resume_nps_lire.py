from experiments.resume_nps_lire import needs_lire, shard_for_group


def test_failed_lire_run_is_selected_but_completed_run_is_not() -> None:
    failed = {
        "lire_build_error": "TypeError",
        "lire_valid_counterfactuals": 0,
    }
    complete = {
        "lire_build_error": None,
        "lire_valid_counterfactuals": 100,
    }

    assert needs_lire(failed, force=False)
    assert not needs_lire(complete, force=False)
    assert needs_lire(complete, force=True)


def test_group_sharding_is_stable_and_in_range() -> None:
    key = ("Seeds", 1000, 10, 1)

    assert shard_for_group(key, 18) == shard_for_group(key, 18)
    assert 0 <= shard_for_group(key, 18) < 18
