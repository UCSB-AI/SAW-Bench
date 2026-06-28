from typing import Tuple

def construct_prompt(question: str, options: list) -> Tuple:    
    """
    Args:
        question (str): question in the dataset
        options (list): list of options 
        num_frames (int): number of frames extracted from the video 
    
    Returns:
        prompt (str): well-constructed prompt
        all_choices (list): list of options (A, B, C, ...)
        index2ans (dict): dictionary of option-answer mapping
    """

    all_choices = [f"{chr(65 + i)}" for i in range(len(options))]
    index2ans = {all_choices[i]: options[i] for i in range(len(options))}

    prompt = f"""You will be provided with a sequence of frames uniformly sampled from a video, the frames are provided in chronological order of the video. Analyze these frames and provide the answer to the question about the video content. Answer the multiple-choice question about the video content. 

You must use these frames to answer the multiple-choice question; do not rely on any externel knowledge or commonsense. 

<question> 
{question} 
</question>

<options> 
{index2ans} 
</options>

PLEASE ANSWER THE QUESTION WITH ONLY THE OPTIONS PROVIDED. When answering, please follow the template provided: 

"options": <your choice> 
"thinking_trace": <your thinking trace>
"""

    return prompt, all_choices, index2ans


def construct_blind_llm_prompt(question: str, options: list) -> Tuple:    

    all_choices = [f"{chr(65 + i)}" for i in range(len(options))]
    index2ans = {all_choices[i]: options[i] for i in range(len(options))}

    prompt = f"""You are tasked with assisting in answering a few difficult questions about short egocentric videos. The goal is to establish a baseline for how many multiple-choice questions (MCQs) can be accurately answered without watching the videos. This may involve identifying poorly crafted distractor options or leveraging general knowledge and logical reasoning when the questions themselves are straightforward.

    You are STRICTLY expected to choose the correct MCQ answer based on your best judgment and provide a one-line reason for your selection.

<question> 
{question} 
</question>

<options> 
{index2ans} 
</options>

DO NOT GENERATE ANSWER SUCH AS 'NOT POSSIBLE TO DETERMINE.' 
"""

    return prompt, all_choices, index2ans


def construct_video_caption_prompt():
    prompt = """MAIN INSTRUCTIONS:

Your task is to analyze video frames extracted uniformly from a short ego-centric video for a detailed video understanding exercise.

I will provide a sequence of images sampled at 2 frames per second (2 fps) from this video.

Examine the video frames closely and generate a comprehensive caption by strictly following the steps below:

Step 1: **Scene Context**
Observe the frames. What is the primary setting and activity in the video?

Step 2: **Motion Description**
Identify and describe any significant motion or actions taking place across the frames.

Step 3: **Spatial Relationship Analysis**
Examine and report the spatial relationships between key objects or entities.
Describe the positioning and orientation of each element relative to others.

Step 4: **Detailed Object Analysis**
List the key objects and entities. Describe visible attributes such as color, shape, texture,
and other notable features with precision (e.g., materials, signage text, tool types, object parts).

Step 5: **Temporal Relationship Context**
Describe any observable temporal progression or changes across the sequence (e.g., before/after changes,
object movement, state changes, action sequences). If no meaningful change is visible, state that explicitly.

Step 6: **Additional Detail-Oriented Observations**
Add any other concrete, detail-oriented observations that could help answer fine-grained questions later
(e.g., small objects, relative distances, occlusions, left/right placement, openings/closures, item locations),
but do not speculate beyond what is visible.

Step 7: **Summary**
Provide a concise yet comprehensive summary capturing the key elements from Steps 1-6.

GUIDELINES:

1. Return your results in a paragraph format with the following fields:
   - Scene Context
   - Motion Description
   - Spatial Relationship Analysis
   - Detailed Object Analysis
   - Temporal Relationship Context
   - Additional Details
   - Summary

2. The total length of the output must not exceed 200 words.
"""
    return prompt



def construct_socratic_llm_prompt(question: str, options: list, video_caption: str) -> Tuple:
    """
    Args:
        question (str): question in the dataset
        options (list): list of options 
        caption (str): caption of the video
            
    Returns:
        prompt (str): well-constructed prompt
        all_choices (list): list of options (A, B, C, ...)
        index2ans (dict): dictionary of option-answer mapping
    """

    all_choices = [f"{chr(65 + i)}" for i in range(len(options))]
    index2ans = {all_choices[i]: options[i] for i in range(len(options))}

    prompt = f"""You will be provided with a textual caption that describes the content of a video. The caption is derived from the video and reflects its observable visual and spatial information. Analyze the caption and answer the multiple-choice question about the video content.

You must use only the information contained in the provided caption to answer the question; do not rely on any external knowledge, assumptions, or commonsense beyond what is explicitly stated in the caption.

<video_caption>
{video_caption}
</video_caption>

<question>
{question}
</question>

<options>
{index2ans}
</options>

PLEASE ANSWER THE QUESTION USING ONLY THE OPTIONS PROVIDED. When answering, strictly follow the template below:

"options": <your choice>
"thinking_trace": <your reasoning based solely on the caption>
"""

    return prompt, all_choices, index2ans