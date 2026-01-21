
import argparse
import torch
import os
import sys
from PIL import Image
import requests
from io import BytesIO

# Ensure current directory is in python path to handle local imports
sys.path.append(os.getcwd())

try:
    from llava.model.builder import load_pretrained_model
    from llava.mm_utils import process_images, get_model_name_from_path, tokenizer_image_token
    from llava.constants import IMAGE_TOKEN_INDEX
except ImportError:
    print("Error: Could not import llava. Please ensure the environment is set up correctly.")
    sys.exit(1)

def main(args):
    # 1. Load Model
    model_name = get_model_name_from_path(args.model_path)
    print(f"Loading model: {model_name} from {args.model_path}")
    
    try:
        tokenizer, model, image_processor, context_len = load_pretrained_model(
            args.model_path, 
            args.model_base, 
            model_name, 
            args.load_8bit, 
            args.load_4bit, 
            device=args.device
        )
    except Exception as e:
        print(f"Error loading model: {e}")
        return

    print(f"Model loaded. Config: {model.config}")

    # 2. Prepare Dummy Data matching EgoVLA requirements
    # This mocks the data preparation found in human_plan/vila_eval/utils/eval_func.py
    
    # Image
    print("Preparing dummy image...")
    image = Image.new('RGB', (336, 336), color='red')
    images_tensor = process_images([image], image_processor, model.config)
    if type(images_tensor) is list:
        images_tensor = [img.to(model.device, dtype=torch.float16) for img in images_tensor]
    else:
        images_tensor = images_tensor.to(model.device, dtype=torch.float16)

    # Text Input (Instruction)
    text = "Detailed Description: A robot interacting with objects. <image>\nAction:"
    input_ids = tokenizer_image_token(text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(model.device)
    
    # Proprioception & Action Placeholders (approximated from usage)
    # The dimensions below are typical placeholders. Actual model might require specific dims.
    proprio_dim = 42 # Common dimension for VLA proprio (6+6+30)
    
    dummy_input = {
        "images": images_tensor,
        "input_ids": input_ids,
        "attention_mask": input_ids.ne(tokenizer.pad_token_id),
        "inference": True,
        
        # EgoVLA Specific Inputs
        "raw_proprio_inputs": torch.zeros(1, 42, device=model.device, dtype=model.dtype),
        "raw_proprio_inputs_2d": torch.zeros(1, 4, device=model.device, dtype=model.dtype),
        "raw_proprio_inputs_3d": torch.zeros(1, 6, device=model.device, dtype=model.dtype),
        "raw_proprio_inputs_rot": torch.zeros(1, 6, device=model.device, dtype=model.dtype),
        "raw_proprio_inputs_handdof": torch.zeros(1, 30, device=model.device, dtype=model.dtype),
        "raw_proprio_inputs_hand_finger_tip": torch.zeros(1, 30, device=model.device, dtype=model.dtype),
        "raw_ee_movement_masks": torch.ones(1, 2, device=model.device, dtype=model.dtype),
        
        # Dummy labels (required if model computes loss inside forward)
        "labels": torch.full_like(input_ids, -100) 
    }
    
    print("Running Model Forward...")
    with torch.inference_mode():
        try:
             output = model(**dummy_input)
             print("\nSuccess! Forward pass completed.")
             
             if hasattr(output, 'prediction'):
                 print(f"Prediction Shape: {output.prediction.shape}")
                 print(f"Prediction Data (first 5 elements): {output.prediction.flatten()[:5]}")
             elif isinstance(output, dict) and 'prediction' in output:
                 print(f"Prediction Shape: {output['prediction'].shape}")
             else:
                 print("Output keys:", output.keys() if hasattr(output, 'keys') else "Unknown output type")
                 
        except Exception as e:
             print(f"Forward failed: {e}")
             print("Trying standard generate() instead (fallback)...")
             try:
                 gen_out = model.generate(input_ids, images=images_tensor)
                 print("Generate Output:", tokenizer.batch_decode(gen_out, skip_special_tokens=True))
             except Exception as e2:
                 print(f"Generate failed: {e2}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True, help="Path to the checkpoint")
    parser.add_argument("--model-base", type=str, default="checkpoints/ego_vla_checkpoint", help="Path to base model if passing a LoRA path")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()
    main(args)
