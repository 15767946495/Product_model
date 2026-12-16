"""ViT-TFT 模型的轻量构建边界。"""

from .models import TFTEncoderForYieldPrediction


def build_model(model_config: dict) -> TFTEncoderForYieldPrediction:
    return TFTEncoderForYieldPrediction(
        soil_dim=model_config.get("soil_dim", 7),
        dynamic_feature_names=model_config["dynamic_feature_names"],
        hidden_size=model_config["hidden_size"],
        num_lstm_layers=model_config.get("num_lstm_layers", 1),
        dropout=model_config.get("dropout", 0.3),
        output_size=model_config.get("output_size", 1),
        num_heads=model_config.get("num_heads", 3),
        vit_freeze_backbone=model_config.get("vit_freeze_backbone", False),
        vit_pretrained=model_config.get("vit_pretrained", True),
        pvt_pretrained_path=model_config.get("vit_pretrained_path", model_config.get("pvt_pretrained_path")),
        vit_image_size=model_config.get("vit_image_size", 224),
        vit_patch_size=model_config.get("vit_patch_size", 16),
        vit_embed_dim=model_config.get("vit_embed_dim", 192),
        vit_depth=model_config.get("vit_depth", 12),
        vit_num_heads=model_config.get("vit_num_heads", 3),
        vit_mlp_ratio=model_config.get("vit_mlp_ratio", 4.0),
        rs_collapse=model_config.get("rs_collapse", False),
        collapse_proj_dim=model_config.get("collapse_proj_dim", 128),
        collapse_demand_weight=model_config.get("collapse_demand_weight", 1.0),
        collapse_supply_weight=model_config.get("collapse_supply_weight", 0.01),
        collapse_max_samples=model_config.get("collapse_max_samples", 1024),
        collapse_gamma=model_config.get("collapse_gamma", 1.0),
        collapse_rho=model_config.get("collapse_rho", 1e-2),
        remote_constant=model_config.get("remote_constant", False),
        rs_as_variable=model_config.get("rs_as_variable", False),
        rs_aux=model_config.get("rs_aux", False),
        rs_feature_dim=model_config.get("rs_feature_dim", 0),
        no_rs_branch=model_config.get("no_rs_branch", False),
        spatial_pool=model_config.get("spatial_pool", "attention"),
        selection_level=model_config.get("selection_level", "grid_day"),
        seq_level=model_config.get("seq_level", "month"),
        input_mode=model_config.get("input_mode", "grid"),
    )
