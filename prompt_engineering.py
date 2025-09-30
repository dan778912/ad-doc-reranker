import json
import boto3
import os
import argparse
import re
from typing import List, Dict
import asyncio
from tqdm.asyncio import tqdm_asyncio
from concurrent.futures import ThreadPoolExecutor
from botocore.exceptions import ClientError
import time

# AWS Bedrock configuration
BEDROCK_REGION = 'us-west-2'
BEDROCK_MODEL_ID = 'meta.llama3-1-8b-instruct-v1:0'

"""
Prompt engineering with multiple strategies, executed in parallel.

To run:
python prompt_engineering.py --ads_file ds/10_sampled_ads.json --output_file 10_prompt_output.json
python prompt_engineering.py --ads_file ds/test_data.json --output_file test_prompt_output.json
python prompt_engineering.py --ads_file ds/train_data.json --output_file train_rewritten_ads.json
"""

def initialize_bedrock():
    """Initializes and returns an AWS Bedrock Runtime client."""
    return boto3.client(
        service_name='bedrock-runtime',
        region_name=BEDROCK_REGION
    )

def invoke_model(client, prompt: str):
    """Invokes the Bedrock model with a given prompt, with retries."""
    max_retries = 5
    base_wait_time = 1  # seconds

    for attempt in range(max_retries):
        try:
            body = {
                "prompt": prompt,
                "max_gen_len": 512,
                "temperature": 0.5,
                "top_p": 0.9
            }
            response = client.invoke_model(
                modelId=BEDROCK_MODEL_ID,
                body=json.dumps(body),
                accept='application/json',
                contentType='application/json'
            )
            
            response_body = json.loads(response.get('body').read())
            return response_body['generation']
        except ClientError as e:
            if e.response['Error']['Code'] == 'ThrottlingException' and attempt < max_retries - 1:
                wait_time = base_wait_time * (2 ** attempt)
                print(f"ThrottlingException caught. Retrying in {wait_time}s...")
                time.sleep(wait_time)
            else:
                print(f"Failed to invoke model after {attempt + 1} attempts due to: {e}")
                return None
        except Exception as e:
            print(f"An unexpected error occurred: {e}")
            return None

def create_prompt(ad: str) -> str:
    return f"""Rewrite the advertisement so that it ranks better in retrieval and its inclusion in LLM responses improve. Here are two examples:
Example 1
Original Ad: Title: Yoga Pants Description: Affordable yoga pants for women, available in multiple colors.
Reasoning: The phrase "affordable yoga pants" is generic. Adding activity-specific and quality-based terms may help.
Rewritten Ad: Title: High-performance women?s yoga leggings Description: great yoga pants for training & Pilates ? breathable, colorful, and comfortable.

Example 2
Original Ad: Title: mugs Description: Buy custom mugs with your name.
Reasoning: This lacks variety and emotional appeal. Including gifting context and materials can help retrieval.
Rewritten Ad: Title: Personalized ceramic mugs Description: perfect gifts with names, photos, or messages.

Your turn
Original Ad: {ad}
Reasoning: 
Rewritten Ad:

"""

def extract_title_description(response_text: str) -> Dict[str, str]:
    if not response_text:
        return {"title": "", "text": ""}

    title_match = re.findall(r'Title:\s*(.*)', response_text)
    description_match = re.findall(r'Description:\s*(.*)', response_text)

    return {
        "title": title_match[-1].strip() if title_match else "",
        "text": description_match[-1].strip() if description_match else ""
    }

# Sync wrapper to call Bedrock
def sync_model_call(client, prompt: str) -> str:
    return invoke_model(client, prompt)

async def run_prompt(ad: Dict, client, executor) -> Dict[str, Dict]:
    ad_text = f"Title: {ad.get('title', '')}\n\nDescription: {ad.get('text', '')}"
    prompt = create_prompt(ad_text)

    loop = asyncio.get_event_loop()
    response_text = await loop.run_in_executor(executor, sync_model_call, client, prompt)
    return extract_title_description(response_text)

async def rewrite_ads_async(ads: List[Dict], client) -> List[Dict]:
    rewritten = []
    executor = ThreadPoolExecutor(max_workers=5)

    async def process_single_ad(ad):
        rewritten_ad = await run_prompt(ad, client, executor)
        return {
            "user_query": ad['user_query'],
            "url": ad['url'],
            "seller": ad['seller'],
            "brand": ad['brand'],
            "source": ad['source'],
            "ad_id": ad['ad_id'],
            "title": rewritten_ad["title"],
            "text": rewritten_ad["text"]
        }

    tasks = [process_single_ad(ad) for ad in ads]
    rewritten = await tqdm_asyncio.gather(*tasks, desc="Rewriting ads", total=len(tasks))

    return rewritten

def main(ads_file: str, output_file: str):
    with open(ads_file, 'r', encoding='utf-8') as f:
        ads = json.load(f)
    print(f"loaded {ads_file}")

    bedrock_client = initialize_bedrock()
    rewritten = asyncio.run(rewrite_ads_async(ads, bedrock_client))

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(rewritten, f, ensure_ascii=False, indent=2)
    print(f"Rewritten ads saved to {output_file}")
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Rewrite ads with multiple prompting strategies using Bedrock Llama.")
    parser.add_argument("--ads_file", type=str, required=True, help="Path to the original ads JSON file.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save the rewritten ads JSON output.")

    args = parser.parse_args()
    main(args.ads_file, args.output_file)