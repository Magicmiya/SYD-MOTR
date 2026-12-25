# SYD-MOTR - Checkpoint key mapping
# SPDX-FileCopyrightText: 2026 MiyaLiu
# SPDX-License-Identifier: LicenseRef-MITNC-1.1

"""Translate serialized SYD-MOTR paper names to the registered module names."""

from collections import OrderedDict
import re


_PAPER_MODULES = {
    "feature_consumer.uqg": "feature_consumer.query_generator",
    "feature_consumer.lam": "feature_consumer.memory_token_extractor",
    "feature_consumer.lcm": "feature_consumer.life_cycle",
}
_REGISTERED_MODULES = {registered: paper for paper, registered in _PAPER_MODULES.items()}
_DECODER_ATTENTION = re.compile(r"^(feature_consumer\.decoder\.decoder\.layers\.\d+\.)(self_attn|rdsa)(?=\.|$)")
_HISTORICAL_MODULES = (
    ("feature_consumer.decoder.query_constructor.track_query_builder", "feature_consumer.uqg.tracking_query_generator"),
    ("feature_consumer.decoder.query_constructor", "feature_consumer.uqg"),
    ("feature_consumer.decoder.memory_token_extractor", "feature_consumer.lam"),
    ("feature_consumer.decoder.input_proj", "feature_extractor.output_proj"),
    ("decoder.query_generator", "feature_consumer.uqg.detection_query_generator"),
    ("decoder.memory_token_extractor", "feature_consumer.lam"),
    ("decoder.input_proj", "feature_extractor.output_proj"),
    ("query_updater", "feature_consumer.uqg.tracking_query_generator"),
    ("life_cycle.instance_aggregator", "feature_consumer.uqg.tracking_query_generator"),
    ("life_cycle", "feature_consumer.lcm"),
    ("backbone", "feature_extractor.backbone"),
    ("encoder", "feature_extractor.encoder"),
    ("decoder", "feature_consumer.decoder"),
)


def checkpoint_module_key(key, *, for_export):
    for old, new in _HISTORICAL_MODULES:
        if key == old or key.startswith(old + "."):
            key = new + key[len(old):]
            break
    parts = key.split(".", 2)
    prefix = ".".join(parts[:2])
    if prefix in _REGISTERED_MODULES:
        key = _REGISTERED_MODULES[prefix] + ("." + parts[2] if len(parts) == 3 else "")
    old_head = "feature_consumer.uqg.detection_query_generator.enc_output."
    if key.startswith(old_head):
        index, sep, suffix = key[len(old_head):].partition(".")
        if index in ("0", "1"):
            key = old_head + ("proj" if index == "0" else "norm") + sep + suffix
    parts = key.split(".", 2)
    prefix = ".".join(parts[:2])
    if not for_export and prefix in _PAPER_MODULES:
        return _PAPER_MODULES[prefix] + ("." + parts[2] if len(parts) == 3 else "")
    return _DECODER_ATTENTION.sub(r"\g<1>" + ("rdsa" if for_export else "self_attn"), key)


def remap_checkpoint_module_keys(state, *, for_export=False, target_state=None):
    """Translate between serialized paper names and registered module names."""
    def target_names(mapping):
        result = {}
        for key in mapping:
            name = checkpoint_module_key(key, for_export=True)
            if name in result:
                raise ValueError(f"Ambiguous target module name: {name}")
            result[name] = key
        return result

    def convert(mapping, registered=None):
        names = target_names(registered) if registered is not None else None
        def translate(key):
            target = checkpoint_module_key(key, for_export=for_export)
            if names is not None:
                target = names.get(checkpoint_module_key(key, for_export=True), target)
            return target
        return _rename_dict(mapping, translate)

    metadata = getattr(state, "_metadata", {})
    if target_state is not None and not any(checkpoint_module_key(k, for_export=False) != k for k in target_state):
        target_state = None
    if target_state is None and not any(checkpoint_module_key(k, for_export=for_export) != k for keys in (state, metadata) for k in keys):
        return state
    result = convert(state, target_state)
    if hasattr(state, "_metadata"):
        result._metadata = convert(metadata, getattr(target_state, "_metadata", None))
    return result


def _rename_dict(mapping, translate):
    result = OrderedDict()
    for old, value in mapping.items():
        key = translate(old)
        if key in result:
            raise ValueError(f"Ambiguous checkpoint name: {key}")
        result[key] = value
    return result
