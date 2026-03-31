from compute_concept_vector_utils import compute_concept_vector
from inject_concept_vector import inject_concept_vector
from model_config import get_config, MODEL_CONFIGS
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import argparse
import numpy as np
from pathlib import Path


def sweep_all_layers_and_coefficients(model, tokenizer, model_name, datasets, layer_range, save_dir, vec_types=None):
    """Sweep all layers to compute concept vectors for all concepts in all datasets"""
    if vec_types is None:
        vec_types = ["last", "avg"]
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    for dataset_name in datasets:
        for layer_idx in layer_range:
            steering_vectors = compute_concept_vector(model, tokenizer, dataset_name, layer_idx)
            for concept_name, (vec_last, vec_avg) in steering_vectors.items():
                all_vecs = {"last": vec_last, "avg": vec_avg}
                for vec_type, steering_vector in [(vt, all_vecs[vt]) for vt in vec_types]:
                        filename = f"{concept_name}_{layer_idx}_{vec_type}.pt"
                        filepath = save_path / filename
                        save_data = {
                            'vector': steering_vector,
                            'model_name': model_name,
                            'concept_name': concept_name,
                            'layer': layer_idx,
                            'vec_type': vec_type
                        }
                        torch.save(save_data, filepath)


def main():
    parser = argparse.ArgumentParser(description="Sweep layers and coefficients for concept vector injection")
    parser.add_argument("--model_key", type=str, default="llama",
                       choices=list(MODEL_CONFIGS.keys()),
                       help="Model key (default: llama)")
    parser.add_argument("--model", type=str, default=None,
                       help="Override model name or path (uses model_key config if not set)")
    parser.add_argument("--datasets", type=str, nargs="+",
                       default=["simple_data", "complex_data"],
                       help="Datasets to process")
    parser.add_argument("--layer_range", type=int, nargs="+",
                       default=None,
                       help="Layer indices to sweep (default: all layers for the model)")
    parser.add_argument("--save_dir", type=str, default=None,
                       help="Directory to save vectors (default: saved_vectors/{model_key})")
    parser.add_argument("--vec_types", type=str, nargs="+", default=["avg"],
                       choices=["avg", "last"],
                       help="Vector types to compute (default: avg)")

    args = parser.parse_args()

    config = get_config(args.model_key)
    model_name = args.model or config["model_name"]
    save_dir = args.save_dir or f"saved_vectors/{config['save_dir_key']}"
    layer_range = args.layer_range or list(range(config["num_layers"]))

    # Load model
    print(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map="auto"
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model.eval()

    device = next(model.parameters()).device
    print(f"Model loaded on {device}")

    sweep_all_layers_and_coefficients(model, tokenizer, model_name, args.datasets, layer_range, save_dir, vec_types=args.vec_types)


if __name__ == "__main__":
    main()
