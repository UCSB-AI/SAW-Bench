from generate_lib.utils import read_video_fps
from openai import OpenAI
import os
import json
from tqdm import tqdm
from generate_lib.constant import GENERATION_TEMPERATURE, GENERATION_TOP_P, SYSTEM_PROMPT, MAX_TOKENS
from generate_lib.construct_prompt import construct_prompt
from dotenv import load_dotenv
load_dotenv()
import logging 
logging.basicConfig(level=logging.INFO, format='[%(levelname)s] %(message)s')
logger = logging.getLogger("Assitant")

def generate_response(model_name: str, 
                      queries: list,
                      fps: int,
                      output_dir: str, 
                      shuffle: bool = False):
    
    logging.info(f"Model: {model_name}")


    client = OpenAI(
        api_key=os.environ.get("DASHSCOPE_API_KEY"),
        base_url="https://dashscope-intl.aliyuncs.com/compatible-mode/v1",
    )

    for query in tqdm(queries):
        id_ = query['id']
        scene_id = query['key'].split("_")[0]
        video_path = os.path.join('videos_compressed', f"Scene_{scene_id}", '.'.join([query['key'], 'mp4']))    
        question = query['question']
        options = query['options']
        optionized_list = [f"{chr(65 + i)}. {option}" for i, option in enumerate(options)]
        gt = optionized_list[query['answer']]


        base64Frames, _ = read_video_fps(video_path=video_path, fps=fps, shuffle=shuffle)
        prompt, all_choices, index2ans = construct_prompt(question=question, 
                                                            options=options)
        print(video_path)

        input_message = [
                {
                    "role": "system",
                    "content": SYSTEM_PROMPT
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "video",
                            "video": [f"data:image;base64,{x}" for x in base64Frames]
                        }
                    ]
                    + [
                        {
                            "type": "text",
                            "text": prompt,
                        }
                    ]
                }
            ]
        
        if "qwen2.5" in model_name:
            completion = client.chat.completions.create(
                model=model_name,
                messages=input_message,
                temperature=GENERATION_TEMPERATURE,
                top_p=GENERATION_TOP_P,
                max_tokens=8192
            )
        else:
            completion = client.chat.completions.create(
                model=model_name,
                messages=input_message,
                temperature=GENERATION_TEMPERATURE,
                top_p=GENERATION_TOP_P,
                max_tokens=MAX_TOKENS,
                reasoning_effort="medium"
            )

        response = json.loads(completion.model_dump_json())
        response_text = response["choices"][0]["message"]["content"]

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