import os
from google import genai
from google.genai import types
import time
from tqdm import tqdm
import json
from generate_lib.constant import GENERATION_TEMPERATURE, GENERATION_TOP_P, SYSTEM_PROMPT, MAX_TOKENS, GENERATION_TOP_K
from generate_lib.construct_prompt import construct_prompt
# from google.genai import HarmCategory, HarmBlockThreshold

MAX_RETRY = 3


from dotenv import load_dotenv
load_dotenv()
import logging

logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')

def generate_response(model_name: str, 
                      queries: list, 
                      fps: int, 
                      output_dir: str,
                      shuffle=False):

    logging.info(f"Model: {model_name}")

    client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

    if model_name == "gemini-3-pro-preview":
        print(f"[INFO] Using 3 pro")
        generation_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=GENERATION_TEMPERATURE,
            max_output_tokens=MAX_TOKENS,
            top_p=GENERATION_TOP_P,
            top_k=GENERATION_TOP_K,
            thinking_config=types.ThinkingConfig(thinking_level="low") 
        )
    elif model_name == "gemini-3.1-pro-preview":
        print(f"[INFO] Using 3.1 pro")
        generation_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=GENERATION_TEMPERATURE,
            max_output_tokens=MAX_TOKENS,
            top_p=GENERATION_TOP_P,
            top_k=GENERATION_TOP_K,
            # thinking_config=types.ThinkingConfig(thinking_level="low") 
        )
    else:
        generation_config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            max_output_tokens=MAX_TOKENS,
            temperature=GENERATION_TEMPERATURE,
            top_p=GENERATION_TOP_P,
            top_k=GENERATION_TOP_K,
            # thinking_config=types.ThinkingConfig(thinking_level=thinking_mode),
            # thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget)
        )
    
    for query in tqdm(queries):
        id_ = query['id']
        scene_id = query['key'].split("_")[0]
        video_path = os.path.join('videos_compressed', f"Scene_{scene_id}", '.'.join([query['key'], 'mp4']))
        question = query['question']
        options = query['options']
        optionized_list = [f"{chr(65 + i)}. {option}" for i, option in enumerate(options)]
        gt = optionized_list[query['answer']]


        # construct prompt
        prompt, all_choices, index2ans = construct_prompt(question=question,
                                                          options=options)

        if os.path.exists(video_path):
            video_byptes = open(video_path, "rb").read()
        else:
            print("*********************************************************")
            print(f"{video_path} doesn't exist, please check!!!")
            print("*********************************************************")
            break

        response = client.models.generate_content(
            model = model_name,
            contents = types.Content(
                parts = [
                    types.Part(
                        inline_data=types.Blob(data=video_byptes, mime_type="video/mp4"),
                        video_metadata=types.VideoMetadata(fps=fps)
                    ),
                    types.Part(text=prompt)
                ]
            ),
            config=generation_config
        )

        response_text = response.text

        
        if response_text is None:
            print("No results...")
            print(response)
            break

            
        with open(output_dir, "a") as f:
            f.write(json.dumps(
                {
                    "id": id_,
                    "question": question,
                    "response": response_text,
                    "all_choices": all_choices,
                    "index2ans": index2ans,
                    'gt': gt
                }
            ) + "\n")