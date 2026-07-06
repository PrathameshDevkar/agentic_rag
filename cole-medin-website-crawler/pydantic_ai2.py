from __future__ import annotations as _annotations

from dataclasses import dataclass
from dotenv import load_dotenv
import logfire
import asyncio
import os
import json
from functools import partial
from typing import List

from pydantic_ai import Agent, RunContext
from litellm import completion

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from sentence_transformers import SentenceTransformer

from crawl_pydantic_2 import get_embedding_async

from colorama import Fore

load_dotenv()

llm = os.getenv("LLM", "huggingface/meta-llama/Llama-3.1-8B-Instruct")
api_key = os.getenv("HUGGINFACE_API_KEY")

chroma_client = chromadb.PersistentClient(path = "./crawl_rag_agent_1")

st_ef = SentenceTransformerEmbeddingFunction(
            model_name = r"C:\Users\Prathamesh\langchain_campusx\huggingface_model\minilm_emb_model"
            )

collection = chroma_client.get_or_create_collection(
    name = "pydantic_docs",
    metadata= {"hnsw:space":"cosine"},
    embedding_function = st_ef
)

@dataclass
class PydanticAIDeps:
    chroma_collection: chromadb.Collection
    
system_prompt = """
You are an expert on Pydantic AI - a python AI agent framework that you have access to all the documentation for,
including examples ,an API reference and other resources to help you build Pydantic AI agents.

Your only job is to assist with this and you dont answer any other questions beside s describing what you are able to do.

Don't ask the user before taking any action, just do it. Always refer to the documentation with the
provided tools before answering the user's question unles you have already.

When you first look at the documentation, always start with RAG.
Then also always check the list of available documnetation pages and retrieve the content of pages if it'll help.
Always let the user know when you didnt find the answer in the documentation or the right URL - be honest

"""
    
def _sync_completion(messages:list) -> str:
    """Sync litellm call - will be wrapped in run_in _executor for async use"""
    response = completion(
        model = llm,
        api_key = api_key,
        messages = messages
    )
    return response.choices[0].message.content

async def async_completion(messages:list) ->str:
    "Async wrapper around sync litellm completion"
    
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(None, partial(_sync_completion, messages))

#Agent setup
pydantic_ai_expert = Agent(
    llm,
    system_prompt = system_prompt,
    deps_type = PydanticAIDeps,
    retries = 2
)

#tool1: retrive the relevant documentation
@pydantic_ai_expert.tool
async def retrieve_relevant_documentation(ctx: RunContext[PydanticAIDeps], user_query: str) ->str:
    """
    retrieve relevant documentation chunk based on user query with rag.
    
    Args:
        ctx: the context including the chromadb collection
        user_query: the user's question
        
    return:
         a formatted string containing top 5 modt relevant chunks
    
    """
    try:
        query_embedding = await get_embedding_async(user_query)
        
        #vector similarity search
        results = ctx.deps.chroma_collection.query(
            query_embeddings = [query_embedding],
            n_results = 5,
            where = {"source":"pydantic_ai_docs"},
            include = ["documents", "metadatas"]
        )
        
        print(Fore.YELLOW + f"\n\n===result in the retrieve relebant documentation tool:{results}===\n\n")
        
        if not results["ids"][0]:
            return "No relevant documentation chunks found"
        
        #format results
        formatted_chunks = []
        for i in range(len(results["ids"][0])):
            title = results["metadatas"][0][i]["title"]
            content = results["documents"][0][i]
            formatted_chunks.append(f"#{title}\n{content}")
            
        return "\n\n---\n\n".join(formatted_chunks)
    except Exception as e:
        print(f"error during the retrieving relevant documentation chunks- {e}")
        return f"Error retrieving documentation: {str(e)}"

#tool 2: list documentation pages
@pydantic_ai_expert.tool
async def list_documentation_pages(ctx: RunContext[PydanticAIDeps]) -> list[str] :
    """
    retrieve list of all available pydantic ai documentation pages.
    
    returns:
        list of unique urls of pydantic ai documentation
    """
    try:
        #get all the urls from the database wher ethe source is pydantic ai
        result = ctx.deps.chroma_collection.get(
            where={"source":"pydantic_ai_docs"},
            include = ["metadatas"]
        )
        
        if not result["ids"]:
            return []
        
        urls = sorted(set(meta["url"] for meta in result["metadatas"]))
        
        return urls
    
    except Exception as e:
        print(f"Error during retrieving the documentation pages: {e}")
        return []
    
    
#tool 3: get the page content
@pydantic_ai_expert.tool
async def get_page_content(ctx: RunContext["PydanticAIDeps"], url: str) -> str:
    """
    Retrieve the full content of a specific documentation page by combining all its chunks
    
    Args:
        ctx: the context including the chromadb colection
        url: the url of the page to retrieve the content
        
    Returns:
        str: the complete page content with all the chunks combined as a string
    """
    try:
        #get all chunks for this url
        results = ctx.deps.chroma_collection.get(
            where={
                "$and" :[
                    {"url": {"$eq": url}},
                    {"source":{"$eq":"pydantic_ai_docs"}}
                ]
            },
            include=["documents","metadatas"]
        )
        
        if not results["ids"]:
            return f"No content found:{url}"
        
        #sort by chunk number
        chunks = sorted(
            zip(results["metadatas"], results["documents"]),
            key=lambda x: x[0]['chunk_number']
        )
        
        print(Fore.YELLOW + f"\n\n==chunks in the get page content tool are: {chunks}==\n\n")
        
        #format
        page_title = chunks[0][0]["title"].split(' - ')[0]
        formatted_content = [f"#{page_title}\n"]
        for metadata, content in chunks:
            formatted_content.append(content)
        
        return "\n\n".join(formatted_content)
    
    except Exception as e:
        print(f"Error retrieving page content: {e}")
        return f"Error retrieving page content: {str(e)}"    
    
    
    
#main entry point
async def main():
    deps = PydanticAIDeps(
        chroma_collection = collection
    )
    
    print("pydantic ai expert is ready, type exit to quit")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() == "exit":
            break
        
        result = await pydantic_ai_expert.run(user_prompt = user_input, deps = deps)
        print(Fore.GREEN + f"\n\n===The ai response is: {result}===\n\n")
        
if __name__ == "__main__":
    asyncio.run(main())