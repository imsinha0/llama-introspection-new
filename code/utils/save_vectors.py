from compute_concept_vector_utils import compute_concept_vector, get_model_short_name
from inject_concept_vector import inject_concept_vector
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch
import argparse
import numpy as np
from pathlib import Path

def sweep_all_layers_and_coefficients(model, tokenizer, model_name, datasets, layer_range, save_dir):
    """Sweep all layers to compute concept vectors for all concepts in all datasets"""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)
    for dataset_name in datasets:
        for layer_idx in layer_range:
            steering_vectors = compute_concept_vector(model, tokenizer, dataset_name, layer_idx)
            for concept_name, (vec_last, vec_avg) in steering_vectors.items():
                for vec_type, steering_vector in [("last", vec_last), ("avg", vec_avg)]:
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
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B-Instruct",
                       help="Model name or path")
    parser.add_argument("--datasets", type=str, nargs="+",
                       default=["simple_data", "complex_data"],
                       help="Datasets to process")
    parser.add_argument("--layer_range", type=int, nargs="*", default=None,
                       help="Layer indices to sweep (default: all layers from model.config.num_hidden_layers)")
    parser.add_argument("--save_dir", type=str, default=None,
                       help="Directory to save vectors (default: data/saved_vectors/{model_short_name})")

    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()

    short = get_model_short_name(tokenizer)
    if args.save_dir is None:
        # Resolve to project_root/data/saved_vectors/{short}
        project_root = Path(__file__).resolve().parent.parent.parent
        args.save_dir = str(project_root / "data" / "saved_vectors" / short)
    if args.layer_range is None or len(args.layer_range) == 0:
        n_layers = model.config.num_hidden_layers
        args.layer_range = list(range(n_layers))
        print(f"Layer range from model config: 0..{n_layers - 1} ({n_layers} layers)")
    else:
        print(f"Layer range from CLI: {args.layer_range}")
    print(f"Save dir: {args.save_dir}")

    sweep_all_layers_and_coefficients(model, tokenizer, args.model, args.datasets, args.layer_range, args.save_dir)

if __name__ == "__main__":
    main()
