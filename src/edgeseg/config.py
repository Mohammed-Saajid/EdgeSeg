from pathlib import Path
from typing import Literal
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

class Config(BaseModel):
    model_config = ConfigDict(extra='forbid')
    data_root: Path
    output_dir: Path = Path('runs')
    experiment: str = 'edgeseg'
    seed: int = 42
    height: int = Field(384, gt=0)
    width: int = Field(480, gt=0)
    batch_size: int = Field(8, ge=2)
    workers: int = Field(2, ge=0)
    epochs: int = Field(30, ge=1)
    learning_rate: float = Field(1e-4, gt=0)
    encoder: str = 'tu-mobilenetv3_large_100'
    encoder_weights: str | None = 'imagenet'
    amp: bool = True
    ignore_class: str | None = 'Void'
    loss: Literal['ce', 'weighted_ce', 'ce_dice'] = 'ce'
    augment: bool = False
    deterministic: Literal['strict', 'warn', 'off'] = 'warn'
    profile: bool = False
    dataset_fingerprinting: bool = False
    checkpoint_upload_interval: int = Field(5, ge=1)
    mask_color_tolerance: float = Field(64.0, ge=0)

    @field_validator('deterministic', mode='before')
    @classmethod
    def legacy_determinism(cls, value):
        if isinstance(value, bool):
            return 'warn' if value else 'off'
        return value

def load_config(path: str | Path) -> Config:
    return Config.model_validate(yaml.safe_load(Path(path).read_text()))
