#
# Copyright 2024 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#

import os
import re
from dotenv import load_dotenv
from transformers import AutoProcessor, Gemma3ForConditionalGeneration
from PIL import Image
import requests
import torch

# set Gemma model version
gemma_model_id =  "google/gemma-3-12b-it"

def initialize_model():
    """Loads environment variables and configures the Gemma model."""
    load_dotenv()
    gemma = Gemma3ForConditionalGeneration.from_pretrained(
        gemma_model_id, device_map="auto"
    ).eval()
    return gemma  # Return the initialized model

gemma_processor = AutoProcessor.from_pretrained(gemma_model_id)

def create_model_instance():
    """Creates a message processor function with a persistent model."""
    model = initialize_model()

    def process_message(prompt_text):
        """Processes a message using a local Gemma model."""
        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": """
You are a helpful assistant.
You are assisting a programmer with coding tasks.
If requested to write code you will do so, following the instructions to the letter.
You will not however explain everything you did, and you will output only the code requested.
You are paying attention to exact style of the code given and will try to reproduce it in any new code added or where it is modified.
Here you take particular care to align assignment operators especially, but also ternary operators, and really all operators and other symbols above eachother where possible.
"""}]
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"{prompt_text}"}
                ]
            }
        ]
        inputs = gemma_processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt"
        ).to(model.device, dtype=torch.bfloat16)

        input_len = inputs["input_ids"].shape[-1]

        with torch.inference_mode():
            generation = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
            generation = generation[0][input_len:]

        response = gemma_processor.decode(generation, skip_special_tokens=True)
        return response

    return process_message

def get_model_id():
    return gemma_model_id

# default method for local testing
if __name__ == "__main__":
    process_message = create_model_instance()
    process_message("roses are red")
