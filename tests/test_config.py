"""Settings and the config hash committed alongside every metric."""

import pytest

from veritas.config import Settings, UnknownSettingError, load_settings


def test_config_hash_is_stable_for_identical_settings():
    assert Settings().config_hash == Settings().config_hash


def test_config_hash_changes_when_a_result_affecting_field_changes():
    base = Settings()
    tweaked = base.model_copy(update={"span_alignment_threshold": 0.5})
    assert base.config_hash != tweaked.config_hash


def test_config_hash_ignores_paths(tmp_path):
    # Moving artifacts must not invalidate a recorded metric.
    base = Settings()
    relocated = base.model_copy(update={"artifacts_dir": tmp_path, "cache_dir": tmp_path})
    assert base.config_hash == relocated.config_hash


def test_settings_are_frozen():
    settings = Settings()
    try:
        settings.seed = 1
    except Exception:
        return
    raise AssertionError("Settings must be immutable")


def test_env_override_is_applied(monkeypatch):
    monkeypatch.setenv("VERITAS_LLM_MODEL", "claude-sonnet-5")
    assert Settings().llm_model == "claude-sonnet-5"


def test_misspelled_env_setting_is_rejected(monkeypatch):
    # pydantic-settings ignores unrecognized prefixed vars. A silently-ignored
    # VERITAS_LLM_MODLE would run the default model while the operator — and the
    # config hash — both claimed otherwise.
    monkeypatch.setenv("VERITAS_LLM_MODLE", "claude-sonnet-5")
    with pytest.raises(UnknownSettingError, match="VERITAS_LLM_MODLE"):
        load_settings()


def test_valid_env_setting_passes_the_typo_check(monkeypatch):
    monkeypatch.setenv("VERITAS_SEED", "7")
    assert load_settings().seed == 7
