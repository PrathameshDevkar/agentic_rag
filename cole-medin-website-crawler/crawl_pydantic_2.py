import os
import sys
import json
import asyncio
import requests
from xml.etree import ElementTree
from typing import Dict, List, Any
from dataclasses import dataclass
from datetime import datetime, timezone
from urllib.parse import urlparse
from dotenv import load_dotenv
from colorama import Fore
from functools import partial

from crawl4ai import AsyncWebCrawler, BrowserConfig, CrawlerRunConfig, CacheMode
from litellm import completion

import chromadb
from dotenv import load_dotenv

from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat

from sentence_transformers import SentenceTransformer

load_dotenv()

api_key= os.getenv("HUGGINGFACE_API_KEY")

#initialize chromadb
chroma_client = chromadb.PersistentClient(path = "./crawl_rag_agent_1")
collection = chroma_client.get_or_create_collection(name = "pydantic_docs")

emb_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

@dataclass
class ProcessedChunk:
    url: str
    chunk_number: int
    title: str
    summary: str
    content: str
    metadata: Dict[str, Any]
    embedding: List[float]
    
def chunk_text(text:str) -> List[str]:
    chunks = []
    docs = DocumentConverter().convert_string(text, format=InputFormat.MD).document
    chunker=HybridChunker()
    chunk = chunker.chunk(dl_doc = docs)
    o=0
        
    for i in chunk:
        if o<=2:
            print(Fore.YELLOW + f"\n\nchunk is:{i}\ntype of chunk text:{type(i.text)}\n\n" + Fore.RESET)
            o+=1
        chunks.append(i.text)
    
    return chunks
    

def get_title_and_summary(chunk: str, url: str) -> Dict[str, str]:
    
    system_prompt = """You are an AI that extracts titles and summaries from documentation chunks.
    Return JSON object with 'title' and 'summary' keys.
    
    For title: if this seems start of a document, extract its title. If it's a middle chunk, derive a descriptive title.
    For summary: Create a concise summary of main points in the chunk.
    
    Keep both title and summary concise but informative.
    """
    
    try:
        response =  completion(
            model = "huggingface/meta-llama/Llama-3.1-8B-Instruct",
            api_key = api_key,
            messages = [
                {
                    "role":"system", "content":system_prompt
                },
                {
                    "role": "user", "content": f"URL: {url}\n\nContent:\n{chunk}..."
                }
            ],
            response_format={"type":"json_object"}
        )
        
        return json.loads(response.choices[0].message.content)
    
    except Exception as e:
        print(Fore.RED + f"\n\nerror generating title and summary: {e}")
        return{"title":"error in generating title", "summary":"error generating summary"}

async def get_title_and_summary_async(chunk: str, url: str) -> Dict[str, str]:
    """Async wrapper around sync litellm completion"""
    loop = asyncio.get_event_loop()
    
    # run_in_executor runs the sync function in a separate thread
    # so it doesn't block the async event loop
    result = await loop.run_in_executor(
        None,                                        # uses default ThreadPoolExecutor
        partial(get_title_and_summary, chunk, url)   # sync function + args
    )
    return result

def get_embedding(text:str) -> List[float]:
    """Generate text embeddings"""
    try:
        embeddings = emb_model.encode(text)
        return embeddings.astype(float).tolist() # even if this shows as error its not, as the embedding model returns numpy array not tensor.
    
    except Exception as e:
        print(Fore.RED + f"\n\nError while generating embeddings: {e}" + Fore.RESET)
        return [0] * 384
    
async def get_embedding_async(text: str) -> List[float]:
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        None,
        partial(get_embedding, text)
    )
    return result


async def process_chunk(chunk:str, chunk_number: int, url: str) -> ProcessedChunk:
    """Process single chunk of text"""
    extracted, embeddings = await asyncio.gather(
        get_title_and_summary_async(chunk, url),
        get_embedding_async(chunk)
    )
    
    print(Fore.YELLOW + f"\n\nextracted is:{extracted}\n\n" + Fore.RESET)
    
    #create metadata
    metadata = {
        "source":"pydantic_ai_docs",
        "chunk_size": len(chunk),
        "crawled_at": datetime.now(timezone.utc).isoformat(),
        "url_path":urlparse(url).path,
        "url": url,
        "chunk_number": chunk_number,
        "title":extracted["title"],
        "summary":extracted["summary"]
    }
    print(Fore.YELLOW + f"\n\nmetadata is:{metadata}\n\n" + Fore.RESET)

    return ProcessedChunk(
        url=  url,
        chunk_number = chunk_number,
        title= extracted["title"],
        summary= extracted["summary"],
        content = chunk,
        metadata = metadata,
        embedding = embeddings
    )
    
def insert_chunk(chunk: ProcessedChunk):
    """Insert the processed chunk into Chromadb"""
    try:
        chunk_id= f"{chunk.url}_{chunk.chunk_number}"
        
        collection.add(
            ids = [chunk_id],
            documents = [chunk.content],
            embeddings = [chunk.embedding],
            metadatas = [chunk.metadata]
        )
        
        print(Fore.GREEN + f"Inserted chunk {chunk.chunk_number} for url {chunk.url}")
        
    except Exception as e:
        print(Fore.RED + f"error during inserting chunk: {e}" + Fore.RESET)
        
async def process_and_store_document(url:str, markdown:str):
    chunks = chunk_text(markdown)
    
    tasks = [process_chunk(chunk, i, url) for i,chunk in enumerate(chunks[:2])]
    print(Fore.YELLOW + f"\n\ntasks are:{tasks}\n\n" + Fore.RESET)
    processed_chunks = await asyncio.gather(*tasks)
    print(Fore.YELLOW + f"\n\nprocessed_chunks are:{processed_chunks}\n\n" + Fore.RESET)

    for chunk in processed_chunks:
        insert_chunk(chunk)
    
async def crawl_parallel(urls: List[str], max_concurrent: int = 5):
    """Crawl multiple URLs in parallel with a concurrency limit."""
    browser_config = BrowserConfig(
        headless=True,
        verbose=False,
        extra_args=["--disable-gpu", "--disable-dev-shm-usage", "--no-sandbox"],
    )
    crawl_config = CrawlerRunConfig(cache_mode=CacheMode.BYPASS)

    # Create the crawler instance
    crawler = AsyncWebCrawler(config=browser_config)
    await crawler.start()

    try:
        # Create a semaphore to limit concurrency
        semaphore = asyncio.Semaphore(max_concurrent)
        
        async def process_url(url: str):
            async with semaphore:
                result = await crawler.arun(
                    url=url,
                    config=crawl_config,
                    session_id="session1"
                )
                if result.success:
                    print(f"Successfully crawled: {url}")
                    await process_and_store_document(url, result.markdown.raw_markdown)
                else:
                    print(f"Failed: {url} - Error: {result.error_message}")
        
        # Process all URLs in parallel with limited concurrency
        await asyncio.gather(*[process_url(url) for url in urls[:2]])
    finally:
        await crawler.close()

def get_pydantic_ai_docs_urls() -> List[str]:
    """Get URLs from Pydantic AI docs sitemap."""
    sitemap_url = "https://docling-project.github.io/docling/sitemap.xml"
    try:
        response = requests.get(sitemap_url)
        response.raise_for_status()
        
        # Parse the XML
        root = ElementTree.fromstring(response.content)
        
        # Extract all URLs from the sitemap
        namespace = {'ns': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
        urls = [loc.text for loc in root.findall('.//ns:loc', namespace)]
        
        return urls
    except Exception as e:
        print(f"Error fetching sitemap: {e}")
        return []

async def main():
    # Get URLs from Pydantic AI docs
    urls = get_pydantic_ai_docs_urls()
    if not urls:
        print("No URLs found to crawl")
        return
    
    print(f"Found {len(urls)} URLs to crawl")
    await crawl_parallel(urls[:5])

if __name__ == "__main__":
    asyncio.run(main())
    
    
"""
To understand exactly how **Synchronous (Sync)** and **Asynchronous (Async)** programming work in your file, let's break down the core concepts piece by piece and trace exactly how they interact with your code.

---

### 1. Sync vs. Async (The Big Picture)

* **Synchronous (Sync):** Tasks are executed sequentially, one after the other. If a task takes a long time (like a network request or heavy AI processing), the entire program halts ("blocks") and waits for it to finish.
* *In your code:* Look at `get_pydantic_ai_docs_urls()`. It uses the `requests` library. When `requests.get(sitemap_url)` runs, Python sits completely idle doing nothing else until the server responds.


* **Asynchronous (Async):** Tasks can run concurrently on a single thread. When an async task hits a waiting period (like downloading a web page), it voluntarily gives up control so other tasks can run in the meantime ("non-blocking").
* *In your code:* Look at `crawl_parallel()`. It triggers `crawler.arun()` for multiple URLs. Instead of waiting for URL 1 to completely finish downloading before starting URL 2, it kicks off downloads for multiple URLs at the same time.



---

### 2. The Event Loop

The **Event Loop** is the heart of any asynchronous Python application. Think of it as a central manager or a project director running an infinite loop. It keeps track of all active asynchronous tasks, pauses tasks that are waiting for something, and schedules tasks that are ready to run.

* **How it starts:** In your code, the loop is born at the very bottom:
```python
if __name__ == "__main__":
    asyncio.run(main())

```


`asyncio.run(main())` does three things:
1. Instantiates a brand new Event Loop.
2. Takes your `main()` coroutine and registers it as the main entry point.
3. Runs the loop until `main()` finishes, then safely shuts down the loop.



---

### 3. Coroutine Objects

When you write `async def function_name():`, you are defining a **coroutine function**. A common misconception is that calling this function executes it. **It does not.** Calling an async function merely returns a **Coroutine Object**—essentially a wrapper around a promise to do work later.

Look closely at this snippet from your `process_and_store_document` function:

```python
tasks = [process_chunk(chunk, i, url) for i, chunk in enumerate(chunks[:2])]
print(Fore.YELLOW + f"\n\ntasks are:{tasks}\n\n" + Fore.RESET)

```

When your print statement runs, it output something like: `tasks are: [<coroutine object process_chunk at 0x...>, <coroutine object process_chunk at 0x...>]`.

No chunks have actually been processed yet! To make a coroutine object actually execute, you must pass it to the Event Loop using keywords like `await` or utilities like `asyncio.gather()`.

```python
processed_chunks = await asyncio.gather(*tasks)

```

The `await` keyword tells the Event Loop: *"Pause this current function right here, hand these coroutine objects over to the event loop to execute, and do not resume this line until they are fully complete."* While the event loop is running those tasks, your main thread remains free to handle other events.

---

### 4. Why `run_in_executor` and `partial` are Required

This is the most advanced and brilliant part of your script.

`asyncio` runs on a **single thread**. If you attempt to execute a heavy, CPU-bound calculation (like generating embeddings via `SentenceTransformer`) or a blocking network request (like `litellm.completion`) directly inside an async block, **the entire Event Loop freezes**. The loop cannot jump to other tasks because that single thread is trapped inside the heavy calculation.

To fix this, you used `loop.run_in_executor()` inside `get_embedding_async` and `get_title_and_summary_async`:

```python
async def get_embedding_async(text: str) -> List[float]:
    loop = asyncio.get_event_loop()  # 1. Grab the active Event Loop
    result = await loop.run_in_executor(
        None,                        # 2. Use the default ThreadPoolExecutor
        partial(get_embedding, text) # 3. Wrap the sync function + its arguments
    )
    return result

```

#### Breakdown of how this works:

1. **`asyncio.get_event_loop()`**: This fetches the running loop manager that `asyncio.run()` created.
2. **`None`**: Passing `None` tells Python to spin up a background **Thread Pool** (`ThreadPoolExecutor`).
3. **`partial(get_embedding, text)`**: The `run_in_executor` method expects a function handle without executed arguments (e.g., `func`, not `func(arg)`). `partial` freezes the `get_embedding` function along with its `text` input variable into a single executable object that can be safely passed down and invoked later inside that background thread.
4. **`await loop.run_in_executor(...)`**: This tells the Event Loop: *"Take this heavy synchronous function, run it on a separate background thread so our main thread doesn't choke, and let me know via an `await` signal when that thread finishes its job."*

---

### 5. Step-by-Step Execution Journey of Your File

Let's tie it all together by looking at exactly how data flows through your file from top to bottom when you execute it:

1. **Bootstrap:** `asyncio.run(main())` executes, setting up the Event Loop and launching `main()`.
2. **Synchronous Interlude:** `main()` calls `get_pydantic_ai_docs_urls()`. This is a traditional sync function. It halts everything while `requests.get()` contacts GitHub/Docling to fetch the XML. Once the list of URLs is generated, control returns to `main()`.
3. **Entering the Async Flow:** `main()` calls `await crawl_parallel(urls[:5])`.
4. **Parallel Crawling:** Inside `crawl_parallel()`, the `AsyncWebCrawler` is booted up. You create an inner async function `process_url()`. You pass multiple `process_url()` coroutines into `asyncio.gather(*...)`.
5. **Concurrency Management:** Because you added a `asyncio.Semaphore(max_concurrent)`, even if you pass 100 URLs to `asyncio.gather`, the Event Loop ensures that only up to 5 web pages are actively being downloaded at any precise moment.
6. **Handing off to Processing:** As soon as a single web page finishes crawling successfully, `await process_and_store_document()` is fired for that specific page.
7. **Chunking:** Inside `process_and_store_document()`, the markdown text is split using `chunk_text()`. This happens **synchronously** because text splitting is quick but CPU-heavy.
8. **Gathering Chunk Tasks:** You construct a list of coroutine objects `tasks = [process_chunk(...) ...]`. You then call `await asyncio.gather(*tasks)`, which tells the Event Loop to process these text chunks simultaneously.
9. **Thread Offloading:** Inside `process_chunk()`, you trigger another `asyncio.gather()` for `get_title_and_summary_async()` and `get_embedding_async()`.
* Both of these wrappers use `run_in_executor` to offload their blocking operations (`litellm` API request and `SentenceTransformer` matrix calculations) to **separate background threads**.


10. **Database Insertion:** Once those background threads complete their work and return the embeddings and summaries, control drops down to `insert_chunk()`, which writes the finalized record directly into ChromaDB.
"""
