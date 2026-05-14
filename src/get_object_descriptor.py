import torch
import cv2
import numpy as np
from PIL import Image
from torchvision.transforms.functional import to_tensor, to_pil_image
from transformers import AutoProcessor, AutoModelForImageTextToText
from transformers.image_utils import load_image
import json

def get_object_for_task(task: str, frame) -> str:
    # Load model and processor
    model_id = "LiquidAI/LFM2-VL-3B"
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        device_map="auto",
        dtype="bfloat16"
    )
    processor = AutoProcessor.from_pretrained(model_id)

    # Convert numpy/OpenCV BGR array to PIL RGB if needed
    if isinstance(frame, np.ndarray):
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    else:
        image = frame

    # Make sure the image has 3 channels (RGB)
    if image.mode != "RGB":
        image = image.convert("RGB")

    prompt = f"""
    You are a navigation perception module in a robotics system.

    Task: "{task}"
    Input: An image of the scene is provided

    Your job is to identify a object in the scene that the robot should navigate towards in order to successfully complete the task.

    For example:
        – For go outside task, the object might be "the door", "window", "the exit", etc.

    Return your answer in strictly valid JSON using this exact schema:

    {{
    "target_object": {{
        "description": "<concise physical description of the object>",
        "reasoning": "<a brief explanation of why this object was chosen based on its attributes and affordances>"  # This field is optional and can be omitted if not needed
    }}
    }}

    Rules:

    The description must uniquely identify the object using observable attributes (e.g., type, color, relative position, size, state).

    If no suitable object exists, return:

    {{
    "target_object": null
    }}

    Output must be valid JSON and nothing else.
    """

    conversation = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        },
    ]

    # Generate Answer
    inputs = processor.apply_chat_template(
        conversation,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
        tokenize=True,
    ).to(model.device)

    print("Generating!")

    # Generate
    outputs = model.generate(**inputs, max_new_tokens=124)

    # Get length of input prompt
    input_length = inputs["input_ids"].shape[1]

    # Slice only newly generated tokens
    generated_tokens = outputs[:, input_length:]

    # Decode only assistant response
    output = processor.batch_decode(generated_tokens, skip_special_tokens=True)[0]

    # Try to parse as JSON
    try:
        output_json = json.loads(output)
        target_object_desc = output_json.get("target_object", {}).get("description", None)
        if target_object_desc is None:
            print("No suitable object found for the task.")
            return None
        reasoning = output_json.get("target_object", {}).get("reasoning", None)
        print(output_json)
        if reasoning:
            print(f"Reasoning for choice: {reasoning}")
        return target_object_desc.strip()
    except json.JSONDecodeError:
        print(f"Failed to parse output as JSON: {output}")
        return None