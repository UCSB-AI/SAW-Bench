from generate_lib.utils import read_video, read_video_fps
from openai import OpenAI
import os
import cv2
import json
from tqdm import tqdm
from generate_lib.constant import MAX_TOKENS
from generate_lib.construct_prompt import construct_blind_llm_prompt
import time
from dotenv import load_dotenv
load_dotenv()
import logging 
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger("Assitant")


GPT = "gpt-5.2-2025-12-11"

def generate_response(model_name: str, 
                      queries: list,
                      fps: int,
                      output_dir: str, 
                      shuffle: bool = False):
    
    logging.info(f"Model: {model_name}")


    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

    for query in tqdm(queries):
        print("[INFO] Blind LLM")
        id_ = query['id']

        question = query['question']
        options = query['options']
        optionized_list = [f"{chr(65 + i)}. {option}" for i, option in enumerate(options)]
        gt = optionized_list[query['answer']]

        
        
        prompt, all_choices, index2ans = construct_blind_llm_prompt(question=question, options=options)
        
        input_message = [
                {
                    "role": "user",
                    "content": prompt
                }
            ]

        
        response = client.responses.create(
            model=GPT,
            input=input_message,
            max_output_tokens=MAX_TOKENS,
            reasoning={
                "effort": "medium"
            }
        )

        response_text = response.output_text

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