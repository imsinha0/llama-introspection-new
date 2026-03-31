"""
Model configuration registry for multi-model introspection experiments.
Central source of truth for model-specific constants.
"""

MODEL_CONFIGS = {
    "llama": {
        "model_name": "meta-llama/Meta-Llama-3.1-8B-Instruct",
        "num_layers": 32,
        "hidden_dim": 4096,
        "save_dir_key": "llama",
        "eos_token": "<|eot_id|>",
        "layer_categories": {"Early": (0, 10), "Middle": (11, 21), "Late": (22, 31)},
    },
    "gemma": {
        "model_name": "google/gemma-2-9b-it",
        "num_layers": 42,
        "hidden_dim": 3584,
        "save_dir_key": "gemma",
        "eos_token": "<end_of_turn>",
        "layer_categories": {"Early": (0, 13), "Middle": (14, 27), "Late": (28, 41)},
    },
    "qwen": {
        "model_name": "Qwen/Qwen2.5-7B-Instruct",
        "num_layers": 28,
        "hidden_dim": 3584,
        "save_dir_key": "qwen",
        "eos_token": "<|im_end|>",
        "layer_categories": {"Early": (0, 9), "Middle": (10, 18), "Late": (19, 27)},
    },
}


def get_config(model_key):
    """Get model config by key. Raises KeyError with helpful message if not found."""
    if model_key not in MODEL_CONFIGS:
        raise KeyError(f"Unknown model_key '{model_key}'. Choose from: {list(MODEL_CONFIGS.keys())}")
    return MODEL_CONFIGS[model_key]


def get_default_layers(model_key):
    """Return a sensible default layer sweep for the given model.
    Uses every layer for the first 6, then every 3rd layer after that.
    """
    config = get_config(model_key)
    n = config["num_layers"]
    layers = list(range(min(6, n)))
    layers += list(range(6, n, 3))
    if (n - 1) not in layers:
        layers.append(n - 1)
    return sorted(set(layers))


def get_localization_layers(model_key):
    """Return layers suitable for localization experiments.
    Denser in early layers where introspection is strongest.
    """
    config = get_config(model_key)
    n = config["num_layers"]
    # Every layer 0-5, then every 3rd
    layers = list(range(min(6, n)))
    layers += list(range(8, n, 3))
    return sorted(set(l for l in layers if l < n))


def strip_trailing_eos(formatted_prompt, model_type):
    """Strip model-specific EOS token from the end of a formatted prompt."""
    config = get_config(model_type)
    eos = config["eos_token"]
    if formatted_prompt.endswith(eos):
        formatted_prompt = formatted_prompt[:-len(eos)]
    return formatted_prompt
