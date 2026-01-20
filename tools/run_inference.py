#!/usr/bin/env python3
import argparse
import os
from io import BytesIO

import requests
import torch
from PIL import Image

from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
from llava import conversation as conversation_lib
from llava.conversation import SeparatorStyle, conv_templates
from llava.mm_utils import KeywordsStoppingCriteria, get_model_name_from_path, process_images, tokenizer_image_token
from llava.model.builder import load_pretrained_model
from llava.utils import disable_torch_init


def load_image(image_path: str) -> Image.Image:
    if image_path.startswith("http://") or image_path.startswith("https://"):
        response = requests.get(image_path, timeout=30)
        response.raise_for_status()
        return Image.open(BytesIO(response.content)).convert("RGB")
    return Image.open(image_path).convert("RGB")


def build_prompt(query: str, conv_mode: str):
    if conv_mode == "auto":
        conv = conversation_lib.default_conversation.copy()
    else:
        conv = conv_templates[conv_mode].copy()
    if DEFAULT_IMAGE_TOKEN not in query:
        query = f"{DEFAULT_IMAGE_TOKEN}\n{query}"
    conv.append_message(conv.roles[0], query)
    conv.append_message(conv.roles[1], None)
    return conv.get_prompt(), conv


def get_stop_str(conv) -> str:
    if conv.sep_style == SeparatorStyle.TWO:
        return conv.sep2
    if conv.sep_style == SeparatorStyle.LLAMA_3:
        return conv.sep2
    return conv.sep


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-image inference with EgoVLA/VILA models.")
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--conv-mode", default="auto")
    parser.add_argument("--image-file", required=True)
    parser.add_argument("--query", default="Describe the image.")
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--load-8bit", action="store_true")
    parser.add_argument("--load-4bit", action="store_true")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    disable_torch_init()

    device = args.device
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    if args.conv_mode == "auto":
        conversation_lib.auto_set_conversation_mode(args.model_path)
    elif args.conv_mode not in conv_templates:
        raise ValueError(f\"Unknown conv mode '{args.conv_mode}'. Available: {sorted(conv_templates.keys())}\")

    model_name = get_model_name_from_path(args.model_path)
    tokenizer, model, image_processor, _ = load_pretrained_model(
        args.model_path,
        model_name,
        args.model_base,
        load_8bit=args.load_8bit,
        load_4bit=args.load_4bit,
        device=device,
    )

    image = load_image(args.image_file)
    image_tensor = process_images([image], image_processor, model.config)
    image_dtype = torch.float16 if device == "cuda" else torch.float32
    image_tensor = image_tensor.to(device=device, dtype=image_dtype)

    prompt, conv = build_prompt(args.query, args.conv_mode)
    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0)
    input_ids = input_ids.to(device)

    stop_str = get_stop_str(conv)
    stopping_criteria = KeywordsStoppingCriteria([stop_str], tokenizer, input_ids)

    attention_mask = input_ids.ne(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else None

    with torch.inference_mode():
        output_ids = model.generate(
            input_ids=input_ids,
            images=image_tensor,
            attention_mask=attention_mask,
            do_sample=args.temperature > 0,
            temperature=args.temperature,
            max_new_tokens=args.max_new_tokens,
            stopping_criteria=[stopping_criteria],
        )

    outputs = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    outputs = outputs.strip()
    if stop_str and outputs.endswith(stop_str):
        outputs = outputs[: -len(stop_str)].strip()

    print(outputs)


if __name__ == "__main__":
    main()
