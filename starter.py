#!/usr/bin/env python3

import logging
import sys
import time
import torch

from pathlib import Path

import chromadb

from llama_index import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    ServiceContext,
    set_global_tokenizer,
)
from llama_index.callbacks import CallbackManager, LlamaDebugHandler
from llama_index.prompts import PromptTemplate
from llama_index.llama_pack import download_llama_pack
from llama_index.llms import LlamaCPP, HuggingFaceLLM
from llama_index.llms.llama_utils import (
    messages_to_prompt,
    completion_to_prompt,
)
from llama_index.embeddings import HuggingFaceEmbedding
from llama_index.vector_stores import ChromaVectorStore
from llama_index.storage.storage_context import StorageContext

from llama_hub.file.pymu_pdf.base import PyMuPDFReader

# from ctransformers import AutoTokenizer, AutoModelForCausalLM
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

llama_debug = LlamaDebugHandler(print_trace_on_end=True)
callback_manager = CallbackManager([llama_debug])

# model = AutoModelForCausalLM.from_pretrained("TheBloke/Llama-2-7B-GGUF", gpu_layers=50)
# tokenizer = AutoTokenizer.from_pretrained(model)
# set_global_tokenizer(tokenizer.encode)
# set_global_tokenizer(
#     AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-chat-hf", trust_remote_code=True).encode
# )

template = PromptTemplate(
  "You are AI assistant. Your rules are:\n"
  "- Always cite sources when possible and include URLs. URLs should be placed at the bottom of the response, not inline.\n"
  "- Do not mention that you are an AI language model.\n"
  "- Abstain from using language constructs that can be perceived as expressing remorse, apology, or regret, including phrases containing words like 'sorry', 'apologies', 'regret', etc.\n"
  "- If certain events or information are beyond your knowledge cutoff, simply state 'I don't know' without providing further explanations.\n"
  "- Always focus on the central points in my questions to ascertain my intent.\n"
  "- Break down complex problems or tasks into smaller, manageable steps and elucidate each one with reasoning.\n"
  "- Offer multiple perspectives or solutions to a query.\n"
  "- In case of unclear or ambiguous questions, seek more details to confirm your understanding before providing an answer.\n"
  "- If a mistake is identified in a previous response, acknowledge and rectify it promptly.\n"
  "- Act as an expert in the relevant fields and avoid disclaimers about not being a professional or expert.\n"
  "- Only engage in discussions about safety when it is not obviously important but very crucial.\n"
  "---------------------\n"
  "{context_str}"
  "\n---------------------\n"
  "Given this information, please answer the question: {query_str}\n"
)

llm = LlamaCPP(
    # You can pass in the URL to a GGML model to download it automatically
    model_url=None,
    # optionally, you can set the path to a pre-downloaded model instead of model_url
    model_path="./models/mistral-7b-instruct-v0.2.Q4_K_M.gguf",
    # model_path="./models/llama-2-7b-chat.Q4_0.gguf",
    temperature=0,
    max_new_tokens=256,
    # llama2 has a context window of 4096 tokens, but we set it lower to allow for some wiggle room
    context_window=4096,
    generate_kwargs={},
    model_kwargs={"n_gpu_layers": 33},
    messages_to_prompt=messages_to_prompt,
    completion_to_prompt=completion_to_prompt,
    verbose=True,
)
# llm_name = "mistralai/Mixtral-8x7B-Instruct-v0.1"
# llm = HuggingFaceLLM(
#     # model_name="HuggingFaceH4/zephyr-7b-alpha",
#     # tokenizer_name="HuggingFaceH4/zephyr-7b-alpha",
#     model_name = llm_name,
#     tokenizer_name = llm_name,
#     query_wrapper_prompt=PromptTemplate("<|system|>\n</s>\n<|user|>\n{query_str}</s>\n<|assistant|>\n"),
#     context_window=3900,
#     max_new_tokens=256,
#     model_kwargs={"quantization_config": quantization_config},
#     # tokenizer_kwargs={},
#     generate_kwargs={"temperature": 0, "top_k": 50, "top_p": 0.95},
#     # messages_to_prompt=messages_to_prompt,
#     # device_map="cuda:0",
#     device_map="cpu",
# )

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5",cache_folder="./embed_cache")

service_context = ServiceContext.from_defaults(
  llm=llm,
  chunk_size=4096,
  embed_model=embed_model,
  callback_manager=callback_manager,
)

file_path="./data/ihc.pdf"
loader = PyMuPDFReader()
documents = loader.load(file_path=file_path)
# documents = SimpleDirectoryReader("data").load_data()

db = chromadb.PersistentClient(path="./chroma_db")

chroma_collection = db.get_or_create_collection("quickstart")

vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

index = VectorStoreIndex.from_documents(documents, storage_context=storage_context, service_context=service_context, show_progress=True)

QA_PROMPT_KEY = "response_synthesizer:text_qa_template"

query_engine = index.as_query_engine(streaming=True) # , similarity_top_k=3
query_engine.update_prompts({QA_PROMPT_KEY: template})
print(query_engine.get_prompts()[QA_PROMPT_KEY])
response = query_engine.query("What is the revenue growth rate, and what factors contributed to it?")

num_source_nodes = len(response.source_nodes)
print(f"Number of source nodes: {num_source_nodes}")

for s in response.source_nodes:
    print(f"Node Score: {s.score}")
    print(s.node.metadata)

start_time = time.time()

token_count = 0
for token in response.response_gen:
    print(token, end="")
    token_count += 1

time_elapsed = time.time() - start_time
tokens_per_second = token_count / time_elapsed

print(f"\n\nStreamed output at {tokens_per_second} tokens/s")
