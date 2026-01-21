
import argparse
import torch
import os
import sys
from PIL import Image
import requests
from io import BytesIO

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
    
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        args.model_path, 
        args.model_base, 
        model_name, 
        args.load_8bit, 
        args.load_4bit, 
        device=args.device
    )

    # 2. Prepare Inputs
    print("Preparing inputs...")
    
    # Image
    image = Image.open(args.image_path).convert('RGB')
    images = [image]*6
    images_tensor = process_images(images, image_processor, model.config)
    if type(images_tensor) is list:
        images_tensor = [img.to(model.device, dtype=torch.float16) for img in images_tensor]
    else:
        images_tensor = images_tensor.to(model.device, dtype=torch.float16)

    # Text Input with Action Placeholder
    # Note: We place the action token at the end.
    text = "Detailed Description: A robot interacting with objects. <image>\nAction:"
    input_ids = tokenizer_image_token(text, tokenizer, IMAGE_TOKEN_INDEX, return_tensors='pt').unsqueeze(0).to(model.device)
    
    # Append input_placeholder_start_token_idx (Action Token)
    action_token_id = getattr(model.config, 'input_placeholder_start_token_idx', 31732)
    # We need 60 action tokens (30 steps * 2 arms) based on the user's request for sequence generation
    # The TransformerSplitActV2 will split them into Left (::2) and Right (1::2) streams.
    num_steps = 30
    num_tokens = num_steps * 2
    action_token_tensor = torch.tensor([[action_token_id] * num_tokens], device=model.device)
    input_ids = torch.cat([input_ids, action_token_tensor], dim=1)

    print(f"Input IDs shape: {input_ids.shape} (Appended {num_tokens} action tokens)")

    # 3. Manual Forward Pass (Decomposed)
    print("Running decomposed forward pass...")
    
    with torch.inference_mode():
        # Step A: Prepare Multimodal Inputs (Image + Text Embeddings)
        (
            _, _, attention_mask, _, inputs_embeds, _
        ) = model.prepare_inputs_labels_for_multimodal(
            input_ids, 
            None, # position_ids
            None, # attention_mask (will be created internally)
            None, # past_key_values
            None, # labels
            images_tensor
        )
        
        # Step B: Run LLM Backbone
        print("Running LLM backbone...")
        outputs = model.llm(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True
        )
        
        # Handle case where attention_mask returned is None (common in inference without padding)
        if attention_mask is None:
            # Create a mask of all ones: (Batch, SeqLen)
            seq_len = inputs_embeds.shape[1]
            attention_mask = torch.ones(inputs_embeds.shape[0], seq_len, dtype=torch.bool, device=model.device)
            print(f"Created manual attention_mask with shape: {attention_mask.shape}")
        else:
             print(f"Using returned attention_mask with shape: {attention_mask.shape}")
             attention_mask = attention_mask.bool()
        
        # Step C: Extract Hidden State for the Action Tokens
        # We take the state of the LAST num_tokens 
        last_hidden_state = outputs.hidden_states[-1] # (Batch, SeqLen, Hidden)
        action_token_state = last_hidden_state[:, -num_tokens:, :] # (1, 60, 4096)
        
        print(f"Action token hidden state shape: {action_token_state.shape}")

        # Step D: Run Trajectory Decoder
        print("Running Trajectory Decoder...")
        
        # Prepare Proprioception Inputs (Zero-filled placeholders)
        proprio_dim = 16 
        proprio_inputs = {
            "proprio": torch.zeros(1, proprio_dim, device=model.device, dtype=model.dtype),
            "proprio_2d": torch.zeros(1, 4, device=model.device, dtype=model.dtype),
            "proprio_3d": torch.zeros(1, 6, device=model.device, dtype=model.dtype),
            "proprio_rot": torch.zeros(1, 6, device=model.device, dtype=model.dtype),
            # Important: Hand dim placeholders must match what the model expects
            "proprio_handdof": torch.zeros(1, 30, device=model.device, dtype=model.dtype),
            "proprio_hand_finger_tip": torch.zeros(1, 30, device=model.device, dtype=model.dtype),
            "action_label": None # Not needed for pure inference
        }

        # Call Decoder Inference
        # Flatten latent: (1, 60, 4096) -> (60, 4096)
        traj_output = model.traj_decoder.inference(
            latent=action_token_state.view(-1, action_token_state.shape[-1]),
            input_dict=proprio_inputs,
            memory=last_hidden_state,
            memory_mask=attention_mask, # Already ensured bool above
            return_kl=False
        )

        # 4. Process Output
        pred = traj_output["pred"] # (Batch*Steps, ActionDim) -> (30, 48) because of the reshape in decoder
        # Or maybe it is (TotalTokens/2, 48)? Wait...
        # In transformer.py: output = torch.cat([out_left, out_right], dim=1).reshape(-1, 2 * (3 + 6 + 15))
        # TotalTokens = 60. Left=30, Right=30.
        # Cat dim=1 -> (30, 48). Reshape -> (30, 48).
        # If we have 1 batch, output shape should be (30, 48).
        
        print("\n=== Success! Inference Complete ===")
        print(f"Predicted Action Shape: {pred.shape}")
        
        # Convert to numpy
        pred_np = pred.detach().cpu().numpy()
        
        # Print first step data
        print("First Step Prediction Data:")
        print(pred_np[0])
        
        # Save raw data to file
        output_file = "inference_tensor.txt"
        with open(output_file, "w") as f:
            f.write(f"# Shape: {pred.shape}\n")
            import numpy as np
            np.set_printoptions(threshold=sys.maxsize)
            f.write(str(pred_np))
            
        print(f"\nRaw tensor data saved to {output_file}")
        
        if pred.shape[-1] == 48:
            left_arm = pred_np[0, :24]
            right_arm = pred_np[0, 24:]
            print("\n(First Step View)")
            print(f"Left Arm Trans: {left_arm[:3]}")
            print(f"Right Arm Trans: {right_arm[:3]}")
            
                # Visualization
            try:
                import matplotlib.pyplot as plt
                from mpl_toolkits.mplot3d import Axes3D
                import matplotlib.image as mpimg
                
                print("\nGenerating trajectory visualization...")
                
                # Extract Translations (Batch*Steps, 48)
                left_xyz = pred_np[:, 0:3]
                right_xyz = pred_np[:, 24:27]
                
                # Load Original Image
                try:
                    img = mpimg.imread(args.image_path)
                except Exception as e:
                    print(f"Could not load image for visualization: {e}")
                    img = None

                # Create Composite Figure
                fig = plt.figure(figsize=(15, 6))
                
                # Subplot 1: Original Image
                ax1 = fig.add_subplot(1, 2, 1)
                if img is not None:
                    ax1.imshow(img)
                ax1.set_title(f"Input Image: {os.path.basename(args.image_path)}")
                ax1.axis('off')
                
                # Subplot 2: 3D Trajectory
                ax2 = fig.add_subplot(1, 2, 2, projection='3d')
                
                # Plot Left Arm
                ax2.plot(left_xyz[:, 0], left_xyz[:, 1], left_xyz[:, 2], label='Left Arm', color='blue', marker='o', markersize=3)
                ax2.scatter(left_xyz[0, 0], left_xyz[0, 1], left_xyz[0, 2], color='blue', marker='^', s=100, label='Left Start')
                ax2.scatter(left_xyz[-1, 0], left_xyz[-1, 1], left_xyz[-1, 2], color='blue', marker='x', s=100, label='Left End')
                
                # Plot Right Arm
                ax2.plot(right_xyz[:, 0], right_xyz[:, 1], right_xyz[:, 2], label='Right Arm', color='red', marker='o', markersize=3)
                ax2.scatter(right_xyz[0, 0], right_xyz[0, 1], right_xyz[0, 2], color='red', marker='^', s=100, label='Right Start')
                ax2.scatter(right_xyz[-1, 0], right_xyz[-1, 1], right_xyz[-1, 2], color='red', marker='x', s=100, label='Right End')
                
                ax2.set_xlabel('X (Forward?)')
                ax2.set_ylabel('Y (Lateral?)')
                ax2.set_zlabel('Z (Height?)')
                ax2.set_title('Predicted 3D Trajectory')
                ax2.legend()
                
                traj_viz_path = "trajectory_viz_composite.png"
                plt.savefig(traj_viz_path)
                print(f"Composite visualization saved to {traj_viz_path}")
                
            except ImportError:
                print("matplotlib not found, skipping visualization.")
            except Exception as e:
                print(f"Error during visualization: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--image-path", type=str, default="media/image.png")
    parser.add_argument("--model-base", type=str, default="checkpoints/ego_vla_checkpoint")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    args = parser.parse_args()
    main(args)
