from generate_lib.construct_prompt import construct_prompt
from generate_lib.constant import GENERATION_TEMPERATURE, MAX_TOKENS, SYSTEM_PROMPT, GENERATION_TOP_P
from qwen_vl_utils import process_vision_info
from transformers import AutoModelForImageTextToText, AutoProcessor
import logging
from generate_lib.utils import read_video_fps
import os
from tqdm import tqdm 
import torch
import json


def generate_response(model_name: str, 
                      queries: list,
                      fps: int,
                      output_dir: str,
                      shuffle: bool = False):


    logging.info(f"Model: {model_name}")
    
    model_path = os.path.join("./pretrained", model_name)

    model = AutoModelForImageTextToText.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )

    processor = AutoProcessor.from_pretrained(model_path)


    for query in tqdm(queries):
        id_ = query['id']
        scene_id = query['key'].split("_")[0]
        video_path = os.path.join('videos_compressed', f"Scene_{scene_id}", '.'.join([query['key'], 'mp4']))
        question = query['question']
        options = query['options']
        optionized_list = [f"{chr(65 + i)}. {option}" for i, option in enumerate(options)]
        gt = optionized_list[query['answer']]

        # Read videos
        base64Frames, _ = read_video_fps(video_path=video_path, fps=fps, shuffle=shuffle)
        base64Frames = [f"data:image;base64,{x}" for x in base64Frames]

        # Construct prompt (text part)
        question_prompt, all_choices, index2ans = construct_prompt(question=question, options=options)

        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "video": base64Frames,
                    },
                    {
                        "type": "text", 
                        "text": question_prompt
                    },
                ],
            }
        ]

        # Preparation for inference
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )

        inputs = inputs.to("cuda")

        # Inference
        generated_ids = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False)
        generated_ids_trimmed = [
            out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        response = output_text[0]

        with open(output_dir, "a") as f:
            f.write(json.dumps(
                {
                    "id": id_,
                    "question": question,
                    "response": response,
                    "all_choices": all_choices,
                    "index2ans": index2ans,
                    'gt': gt
                }
            ) + "\n")

        