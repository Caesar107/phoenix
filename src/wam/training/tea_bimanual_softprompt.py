"""Realman slot for the rokae dual-arm tea-snack finetune.

There is no rokae embodiment id. Slot 11 is the pretrained realman prompt,
the same slot the meituan single-arm finetune uses.
"""
from omegaconf import OmegaConf

from wam.datasets.tea_bimanual_joint96 import EMBODIMENT_ID, EMBODIMENT_NAME


def validate_tea_bimanual_prompt(cfg):
    get = lambda key, default=None: OmegaConf.select(cfg, key, default=default)
    if (not get("joint96_posttrain.enabled") or get("local_robot_joint96.enabled")
            or get("resume") is not None or get("local_robot_softprompt.init_checkpoint") is not None
            or get("joint96_posttrain.cached_visuals")):
        raise ValueError("Tea bimanual requires fresh online Joint96 weights-only initialization")
    if any(get(f"data.{split}.domain") != "tea_bimanual" for split in ("train", "val")):
        raise ValueError("Tea-bimanual-only prompt recipe")
    if int(get("joint96_posttrain.tea_bimanual_softprompt.embodiment_id")) != EMBODIMENT_ID:
        raise ValueError("Dual-arm tea uses pretrained realman slot 11")
    if (get("model.action_dit_config.num_embodiments"), get("model.action_dit_config.soft_prompt_tokens")) != (28, 8):
        raise ValueError("Preserve the pretrained 28-slot / 8-token prompt table")
    from wam.model.modules.conditioning.frame_attention import JOINT96_ACTION_VIDEO_ATTENTION
    if get("joint96_posttrain.action_video_attention") != JOINT96_ACTION_VIDEO_ATTENTION:
        raise ValueError("Use matching current/noisy-future Joint attention")


def wrap_tea_bimanual_prompt(model, train, val, cfg, registry):
    del cfg
    if val is None or train is val:
        raise ValueError("Need distinct train and validation readers")
    if registry.content["embodiments"][EMBODIMENT_ID] != EMBODIMENT_NAME or EMBODIMENT_ID not in registry.assigned_ids:
        raise ValueError("Wrong pretrained realman prompt slot")
    train.embodiment_registry = registry
    val.embodiment_registry = registry
    model.soft_prompt_training_contract = {
        "domain": "tea_bimanual",
        "embodiment_id": EMBODIMENT_ID,
        "embodiment_name": EMBODIMENT_NAME,
        "action_space": "dual16_binary_gripper_slots_0_7_16_and_40_47_56",
        "camera": "waist0_left1_right2",
        "cached_visuals": False,
    }
    return train, val
