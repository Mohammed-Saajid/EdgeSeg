from src.edgeseg.config import Config

def build_model(cfg: Config, num_classes: int):
    import segmentation_models_pytorch as smp
    return smp.DeepLabV3Plus(encoder_name=cfg.encoder, encoder_weights=cfg.encoder_weights,
                             in_channels=3, classes=num_classes)
