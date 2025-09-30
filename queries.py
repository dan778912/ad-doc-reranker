import json
import os
import argparse
import asyncio
import boto3
from collections import defaultdict
from typing import List, Dict, Tuple
from functools import partial
from concurrent.futures import ThreadPoolExecutor
import time
import random
from botocore.exceptions import ClientError

# Increased concurrency
executor = ThreadPoolExecutor(max_workers=10)

class FastRateLimitedBedrockClient:
    def __init__(self, client, requests_per_second=5, max_retries=3):
        self.client = client
        self.requests_per_second = requests_per_second
        self.max_retries = max_retries
        self.semaphore = asyncio.Semaphore(requests_per_second * 2)  # Allow bursts
        self.last_request_time = 0
        self.lock = asyncio.Lock()
    
    async def invoke_model_with_retry(self, **kwargs):
        """Fast invoke with minimal waiting and quick retries"""
        async with self.semaphore:
            for attempt in range(self.max_retries):
                try:
                    # Simple rate limiting - just ensure minimum gap between requests
                    async with self.lock:
                        now = time.time()
                        time_since_last = now - self.last_request_time
                        min_gap = 1.0 / self.requests_per_second
                        if time_since_last < min_gap:
                            await asyncio.sleep(min_gap - time_since_last)
                        self.last_request_time = time.time()
                    
                    loop = asyncio.get_event_loop()
                    response = await loop.run_in_executor(
                        executor, 
                        lambda: self.client.invoke_model(**kwargs)
                    )
                    return response
                    
                except ClientError as e:
                    error_code = e.response.get('Error', {}).get('Code', '')
                    
                    if error_code in ['ThrottlingException', 'TooManyRequestsException', 'ServiceQuotaExceededException']:
                        # Quick exponential backoff
                        wait_time = min(2 ** attempt, 4)  # Cap at 4 seconds
                        print(f"Rate limited, quick retry in {wait_time}s (attempt {attempt + 1})")
                        await asyncio.sleep(wait_time)
                        
                        if attempt == self.max_retries - 1:
                            raise Exception(f"Max retries exceeded: {e}")
                    else:
                        raise
                
                except Exception as e:
                    if attempt == self.max_retries - 1:
                        raise
                    await asyncio.sleep(0.5)  # Quick retry for other errors

def initialize_bedrock():
    """Initialize AWS Bedrock client with faster rate limiting"""
    credentials = load_aws_credentials()
    credentials = {k: v for k, v in credentials.items() if v is not None}
    
    raw_client = boto3.client(
        service_name='bedrock-runtime',
        **credentials
    )
    
    # More aggressive rate limiting - adjust based on your quota
    return FastRateLimitedBedrockClient(raw_client, requests_per_second=8)

def load_aws_credentials():
    """Load AWS credentials from config file or use boto3's default credential chain"""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "aws_credentials.json")
    
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            creds = json.load(f)
            return {
                'aws_access_key_id': creds.get('aws_access_key_id'),
                'aws_secret_access_key': creds.get('aws_secret_access_key'),
                'region_name': creds.get('region', 'us-west-2')
            }
    else:
        return {'region_name': 'us-west-2'}

async def invoke_llama_model(rate_limited_client, prompt: str, max_tokens: int = 512, temperature: float = 0.7):
    """Invoke Llama 3.1 8B model via Bedrock"""
    model_id = "meta.llama3-1-8b-instruct-v1:0"
    
    formatted_prompt = f"""<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>"""
    
    request_body = {
        "prompt": formatted_prompt,
        "max_gen_len": max_tokens,
        "temperature": temperature,
        "top_p": 0.9
    }
    
    response = await rate_limited_client.invoke_model_with_retry(
        modelId=model_id,
        body=json.dumps(request_body),
        contentType="application/json",
        accept="application/json"
    )
    
    response_body = json.loads(response['body'].read())
    return response_body.get('generation', '')

async def classify_ad_async(ad, known_domains, known_subdomains, rate_limited_client):
    domain_list = ', '.join(known_domains) if known_domains else 'None'
    subdomain_list = ''
    for domain in known_domains:
        subs = known_subdomains.get(domain, set())
        if subs:
            subdomain_list += f"- {domain}: {', '.join(sorted(subs))}\n"
    if not subdomain_list:
        subdomain_list = 'None'

    prompt = f"""You are classifying product advertisements into specific domains and very specific subdomains.
Domains so far:
{domain_list}

Known subdomains under each domain:
{subdomain_list}

Ad details:
Headline: {ad.get("user_query", "")}
Description: {ad.get("text", "")}
Product: {ad.get("title", "")}
Brand: {ad.get("brand", "")}

Your task:
1. Classify this ad into one of the existing domains and subdomains listed above, if appropriate.
2. If it does not fit into any existing domain or subdomain, propose a new one.
3. Respond **only** in the format: Domain: <domain name> Subdomain: <subdomain name>

Answer:"""
    
    response = await invoke_llama_model(rate_limited_client, prompt, max_tokens=100, temperature=0.3)
    raw_text = response.strip().strip('"')

    domain, subdomain = "Uncategorized", "General"
    try:
        if "Domain:" in raw_text and "Subdomain:" in raw_text:
            parts = raw_text.split("Subdomain:")
            domain_part = parts[0].split("Domain:")[1].strip()
            subdomain_part = parts[1].strip().split('\n')[0].strip()
            domain, subdomain = domain_part, subdomain_part
    except Exception as e:
        print(f"Could not parse domain/subdomain from response: {raw_text}")

    return ad["ad_id"], domain, subdomain

async def generate_queries_async(domain, subdomain, num_queries, rate_limited_client):
    prompt = f"""Generate realistic user LLM chat queries related to the subdomain: "{subdomain}" under the domain: "{domain}".
Generate exactly {num_queries} unique, natural-sounding queries a user might ask to an LLM assistant.
Each query should be on a new line, numbered from 1 to {num_queries}.
Format: 
1. [query]
2. [query]
3. [query]

Generate the queries now:"""
    
    response = await invoke_llama_model(rate_limited_client, prompt, max_tokens=300, temperature=0.8)
    raw_output = response.strip()
    queries = []

    for line in raw_output.splitlines():
        if line.strip():
            parts = line.split(". ", 1)
            if len(parts) == 2:
                query = parts[1].strip()
                query = query.strip('"').strip("'")
                queries.append(query)
            elif not line[0].isdigit():
                queries.append(line.strip().strip('"').strip("'"))

    return queries[:num_queries]

async def process_batch_with_progress(batch_tasks, batch_num, total_batches):
    """Process a batch and show progress"""
    print(f"Processing batch {batch_num}/{total_batches} ({len(batch_tasks)} requests)...")
    start_time = time.time()
    
    results = await asyncio.gather(*batch_tasks, return_exceptions=True)
    
    # Handle any exceptions
    successful_results = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            print(f"Error in batch {batch_num}, request {i}: {result}")
        else:
            successful_results.append(result)
    
    elapsed = time.time() - start_time
    print(f"Batch {batch_num} completed in {elapsed:.1f}s ({len(successful_results)}/{len(batch_tasks)} successful)")
    
    return successful_results

async def process_ads_async(input_file: str, output_file: str, classified_output_file: str, num_queries_per_subdomain: int = 3):
    with open(input_file, 'r', encoding='utf-8') as f:
        ads = json.load(f)

    rate_limited_client = initialize_bedrock()
    known_domains = []
    known_subdomains = defaultdict(set)

    classified_ads = []
    domain_to_subdomains = defaultdict(lambda: defaultdict(list))

    async def classify_with_index(i, ad):
        result = await classify_ad_async(ad, known_domains.copy(), known_subdomains.copy(), rate_limited_client)
        ad_id, domain, subdomain = result
        if (i + 1) % 10 == 0:  # Progress every 10 ads
            print(f"[{i + 1}/{len(ads)}] Classified: {domain}/{subdomain}")
        return result

    # Process ads in larger batches for speed
    BATCH_SIZE = 15  # Increased batch size
    classified_results = []
    
    for batch_start in range(0, len(ads), BATCH_SIZE):
        batch = ads[batch_start: batch_start + BATCH_SIZE]
        batch_tasks = [classify_with_index(i + batch_start, ad) for i, ad in enumerate(batch)]
        
        batch_num = batch_start // BATCH_SIZE + 1
        total_batches = (len(ads) + BATCH_SIZE - 1) // BATCH_SIZE
        
        batch_results = await process_batch_with_progress(batch_tasks, batch_num, total_batches)
        classified_results.extend(batch_results)

    # Update known domains/subdomains
    for ad_id, domain, subdomain in classified_results:
        if domain not in known_domains:
            known_domains.append(domain)
        if subdomain not in known_subdomains[domain]:
            known_subdomains[domain].add(subdomain)

        ad = next(ad for ad in ads if ad["ad_id"] == ad_id)
        domain_to_subdomains[domain][subdomain].append(ad)

        classified_ads.append({
            "id": ad_id,
            "domain": domain,
            "subdomain": subdomain
        })

    # Generate queries in parallel batches
    query_dataset = []
    domain_subdomain_pairs = [
        (domain, subdomain) 
        for domain in domain_to_subdomains 
        for subdomain in domain_to_subdomains[domain]
    ]
    
    print(f"\nGenerating queries for {len(domain_subdomain_pairs)} domain/subdomain pairs...")
    
    async def generate_for_pair(domain, subdomain):
        queries = await generate_queries_async(domain, subdomain, num_queries_per_subdomain, rate_limited_client)
        return [(domain, subdomain, q) for q in queries]
    
    # Process query generation in batches too
    QUERY_BATCH_SIZE = 10
    for batch_start in range(0, len(domain_subdomain_pairs), QUERY_BATCH_SIZE):
        batch = domain_subdomain_pairs[batch_start:batch_start + QUERY_BATCH_SIZE]
        batch_tasks = [generate_for_pair(domain, subdomain) for domain, subdomain in batch]
        
        batch_num = batch_start // QUERY_BATCH_SIZE + 1
        total_batches = (len(domain_subdomain_pairs) + QUERY_BATCH_SIZE - 1) // QUERY_BATCH_SIZE
        
        batch_results = await process_batch_with_progress(batch_tasks, batch_num, total_batches)
        
        for result in batch_results:
            for domain, subdomain, query in result:
                query_dataset.append({
                    "domain": domain,
                    "subdomain": subdomain,
                    "query": query
                })

    # Save results
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(query_dataset, f, ensure_ascii=False, indent=2)
    with open(classified_output_file, 'w', encoding='utf-8') as f:
        json.dump(classified_ads, f, ensure_ascii=False, indent=2)

    print(f"\n? Complete! Processed {len(ads)} ads into {len(known_domains)} domains")
    print(f"?? Generated {len(query_dataset)} queries")
    print(f"?? Saved to {output_file} and {classified_output_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Group ads by domain & subdomain and generate realistic queries.")
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--classified_output_file", type=str, required=True)
    parser.add_argument("--num_queries", type=int, default=3)

    args = parser.parse_args()
    asyncio.run(process_ads_async(args.input_file, args.output_file, args.classified_output_file, args.num_queries))