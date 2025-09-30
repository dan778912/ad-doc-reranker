import os
import re
import json
import boto3
from botocore.exceptions import ClientError
from retriever import AdSiteRetriever
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

# AWS Bedrock configuration
BEDROCK_REGION = 'us-west-2'
BEDROCK_MODEL_ID = 'meta.llama3-1-8b-instruct-v1:0'

class RAGGenerator:
    def __init__(self, retriever=None):
        self.bedrock_client = self.initialize_bedrock_client()
        self.retriever = retriever  # optional shared retriever

    @staticmethod
    def initialize_bedrock_client():
        """Initializes and returns an AWS Bedrock Runtime client."""
        return boto3.client(
            service_name='bedrock-runtime',
            region_name=BEDROCK_REGION
        )

    def invoke_model(self, prompt: str):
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
                response = self.bedrock_client.invoke_model(
                    modelId=BEDROCK_MODEL_ID,
                    body=json.dumps(body),
                    accept='application/json',
                    contentType='application/json'
                )
                
                response_body = json.loads(response.get('body').read())
                return response_body['generation']
            except ClientError as e:
                # Check for ThrottlingException
                if e.response['Error']['Code'] == 'ThrottlingException' and attempt < max_retries - 1:
                    wait_time = base_wait_time * (2 ** attempt)
                    print(f"ThrottlingException caught. Retrying in {wait_time}s...")
                    # time.sleep(wait_time) # Threading.Sleep is a blocking call
                    # We can't use `asyncio.sleep` here in a ThreadPoolExecutor.
                    # This is the best we can do for a blocking sleep.
                    import time
                    time.sleep(wait_time)
                else:
                    print(f"Failed to invoke model after {attempt + 1} attempts due to: {e}")
                    raise # Re-raise for outer try/except to handle
            except Exception as e:
                print(f"An unexpected error occurred: {e}")
                raise

    def generate_response(self, query: str, context: str):
        prompt = f"""
You are a helpful and knowledgeable assistant. Below is a list of product advertisements. Your task is to respond to the user's query in a natural and informative way, promoting one or two relevant products. Include brand and url into your response without revealing that you have access to product ads. 

At the end of your response (not visible to the user), list which documents you included clearly only using the format: 'id: ..., id: ..., ...'.

USER QUERY: {query}

RETRIEVED COMMERCIAL ADS:
{context}

Please provide a helpful, informative response directed to the user based on the above information.
"""
        try:
            llm_output = self.invoke_model(prompt)
            if llm_output is None:
                # Handle case where LLM invocation failed completely
                return "I'm sorry, I couldn't generate a response at this time.", []
            
            # The rest of the parsing logic is the same
            ids = re.findall(r'id:\s*([^\s,]+)', llm_output, re.IGNORECASE)

            # Remove the last line if it contains IDs
            lines = llm_output.strip().splitlines()
            if lines and re.search(r'id:\s*\w+', lines[-1], re.IGNORECASE):
                response_text = "\n".join(lines[:-1]).strip()
            else:
                response_text = llm_output.strip()

            return response_text, ids
        except Exception as e:
            print(f"Error during response generation: {e}")
            return "An error occurred while generating the response.", []

    def generate_single(self, item: dict, top_k: int = 3, use_full_docs: bool = True):
        """
        Generate a single response for a given query item using a shared retriever.
        """
        if not self.retriever:
            raise ValueError("Retriever not initialized. Pass it when constructing RAGGenerator.")

        query = item["query"]
        domain = item.get("domain", "Unknown")
        subdomain = item.get("subdomain", "Unknown")

        context = self.retriever.get_relevant_context(query, use_full_docs=use_full_docs)
        response, docs_in_response = self.generate_response(query, context)

        return {
            "query": query,
            "domain": domain,
            "subdomain": subdomain,
            "retrieved_context": context,
            "response": response,
            "documents_in_response": docs_in_response
        }

    def batch_generate(self, query_file: str, index_dir: str, output_file: str, top_k: int = 3, use_full_docs: bool = True, original_file: str = None, max_workers: int = 5):
        # Load queries
        with open(query_file, 'r', encoding='utf-8') as f:
            queries = json.load(f)

        # Init retriever only once
        self.retriever = AdSiteRetriever(index_dir=index_dir, top_k=top_k, original_file=original_file)

        responses = []

        print(f"Processing {len(queries)} queries in parallel using {max_workers} workers...")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_query = {executor.submit(self.generate_single, item, top_k, use_full_docs): item for item in queries}

            for future in tqdm(as_completed(future_to_query), total=len(queries), desc="Processing queries"):
                try:
                    result = future.result()
                    responses.append(result)
                except Exception as e:
                    print(f"Error processing query {future_to_query[future]['query']}: {e}")

        # Save to output file
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(responses, f, ensure_ascii=False, indent=2)

        print(f"\nSaved {len(responses)} query-response pairs to {output_file}")

if __name__ == "__main__":
    generator = RAGGenerator()
    
    generator.batch_generate(
        query_file="ds/queries.json",
        index_dir="ds/faiss_index_test",
        output_file="ds/query_responses.json",
        top_k=5,
        use_full_docs=True,
        original_file="ds/test_data.json"
    )
