import shutil

import pytest

from ml.models.registry import ModelArtifactError, ModelRegistry
from ml.utils.io import FORMATS, MODELS_DIR, POSITIONS, SCHEMAS_DIR


def test_all_12_models_load():
    registry = ModelRegistry.load()
    assert len(registry) == 12
    for pos in POSITIONS:
        for fmt in FORMATS:
            loaded = registry.get(pos, fmt)
            assert not loaded.model.training  # dropout is off
            assert loaded.predict(loaded.scaler.mean[None, :]).shape == (1,)


def test_missing_model_file_is_a_clear_error(tmp_path):
    models = tmp_path / "models"
    shutil.copytree(MODELS_DIR, models)
    (models / "TE_half_ppr_model.pt").unlink()
    with pytest.raises(ModelArtifactError, match="TE_half_ppr_model.pt"):
        ModelRegistry.load(models, SCHEMAS_DIR)
