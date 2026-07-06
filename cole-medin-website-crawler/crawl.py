""" crawl4ai - helps in web scrapping a website efficiently and qucickly

1) create smart, concise markdown optimized for RAG and finetuning applications.
2) lightning fast
3) fully opensource, can be used with docker and cloud integrations

crawl4ai uses playwright tool under the hood for web scrapping functionalities.
"""

import asyncio
from crawl4ai import *

from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker

from colorama import Fore

async def main():
    result = ""
    async with AsyncWebCrawler() as crawler:
        result = await crawler.arun(
            url = "http://ai.pydantic.dev/"
        )
        
        
    docs = DocumentConverter().convert_string(result.markdown.raw_markdown,format=InputFormat.MD, name = "input_document.md").document
    
    j=0
    for i in docs:
        if j==2:
            break
        j+=1
        print(Fore.YELLOW + f"doc is: {i}")    
    chunker = HybridChunker()
    chunks = chunker.chunk(dl_doc = docs)
    k=0
    for i in chunks:
        if k==2:
            break
        k+=1
        print(Fore.RED + f"chunk is: {i}")
            
if __name__ == "__main__":
    asyncio.run(main())
    
"""
the above code will only give the markdown information of one page. a website can have more than one pages.
so use sitemap. sitemap gives infromation about all tjhe pages and we can use that for scrapping all the pages at once.
"""

"""
ethical scrapping - while scrapping any website check for website/robots.txt first that shows which pages are not allowed tp scrape
# """


from sentence_transformers import SentenceTransformer

sentence = "hi how are you?, i am fine how ar eyou/"

model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
embeddings = model.encode(sentence)
print(embeddings)