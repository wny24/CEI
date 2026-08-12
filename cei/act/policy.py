"""Build LeRobot ACTPolicy for CEI state-only training."""

from __future__ import annotations

from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy


def build_act_policy(
    *,
    state_dim: int,
    action_dim: int,
    chunk_size: int = 100,
    n_action_steps: int | None = None,
    dim_model: int = 512,
    n_heads: int = 8,
    dim_feedforward: int = 3200,
    n_encoder_layers: int = 4,
    n_decoder_layers: int = 1,
    n_vae_encoder_layers: int = 4,
    latent_dim: int = 32,
    kl_weight: float = 10.0,
    dropout: float = 0.1,
    use_vae: bool = True,
) -> ACTPolicy:
    """Construct a state-only ACT policy (no cameras / point cloud).

    LeRobot ACT requires images **or** ``observation.environment_state``.
    We register proprioception under both ``observation.state`` and
    ``observation.environment_state`` so training works on CEI NPZ demos.
    """
    n_action_steps = int(chunk_size if n_action_steps is None else n_action_steps)
    if n_action_steps > chunk_size:
        raise ValueError("n_action_steps must be <= chunk_size")

    input_features = {
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(int(state_dim),)),
        "observation.environment_state": PolicyFeature(
            type=FeatureType.ENV, shape=(int(state_dim),)
        ),
    }
    output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(int(action_dim),)),
    }
    cfg = ACTConfig(
        input_features=input_features,
        output_features=output_features,
        chunk_size=int(chunk_size),
        n_action_steps=n_action_steps,
        n_obs_steps=1,
        dim_model=int(dim_model),
        n_heads=int(n_heads),
        dim_feedforward=int(dim_feedforward),
        n_encoder_layers=int(n_encoder_layers),
        n_decoder_layers=int(n_decoder_layers),
        n_vae_encoder_layers=int(n_vae_encoder_layers),
        latent_dim=int(latent_dim),
        kl_weight=float(kl_weight),
        dropout=float(dropout),
        use_vae=bool(use_vae),
        vision_backbone="resnet18",
        pretrained_backbone_weights=None,
    )
    return ACTPolicy(cfg)
