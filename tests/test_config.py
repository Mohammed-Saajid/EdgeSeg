import pytest
from pydantic import ValidationError
from edgeseg.config import Config

def test_invalid_batch_size():
    with pytest.raises(ValidationError):
        Config(data_root='data',batch_size=1)
