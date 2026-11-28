
import pytest

from src.model_quality_gate import (
    validate_model,
    ModelQualityError,
)


# Test 1: modelo que cumple los requisitos
def test_valid_model():
    assert validate_model(15, 2000) is True


# Test 2: WAPE superior al límite
def test_wape_exceeds_limit():
    with pytest.raises(ValueError):
        validate_model(32, 2000)


# Test 3: RMSE superior al límite
def test_rmse_exceeds_limit():
    with pytest.raises(ValueError):
        validate_model(15, 3000)


# Test 4: métrica obligatoria ausente
def test_missing_metric():
    with pytest.raises(ValueError):
        validate_model(15, None)


# Test 5: valor NaN no permitido
def test_nan_metric():
    with pytest.raises(ValueError):
        validate_model(float("nan"), 2000)

# Test 6: múltiples incumplimientos de calidad
def test_multiple_quality_violations():

    with pytest.raises(ModelQualityError) as exc_info:
        validate_model(25.0, 3000.0)

    # Recuperar el mensaje de la excepción.
    message = str(exc_info.value)

    # Comprobar que se comunican ambos incumplimientos.
    assert "WAPE" in message
    assert "RMSE" in message