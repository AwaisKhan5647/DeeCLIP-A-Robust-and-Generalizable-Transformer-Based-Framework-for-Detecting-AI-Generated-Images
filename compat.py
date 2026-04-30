"""
Compatibility utilities for loading DeeCLIP checkpoints saved with older
transformers/PEFT versions where CLIPVisionModel had a 'vision_model.' wrapper.

New transformers (5.x) exposes layers directly under encoder.layers.* instead
of vision_model.encoder.layers.*.
"""

import re


def remap_checkpoint_keys(state_dict):
    """
    Remap state dict keys from old format (with vision_model. prefix inside
    clip_model.base_model.model.vision_model.*) to new format
    (clip_model.base_model.model.*).
    """
    new_state = {}
    for k, v in state_dict.items():
        # Pattern: clip_model.base_model.model.vision_model.<rest>
        new_k = re.sub(
            r'^(clip_model\.base_model\.model\.)vision_model\.',
            r'\1',
            k
        )
        new_state[new_k] = v
    return new_state
