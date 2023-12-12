#!/usr/bin/env python3

import logging
import sys
import time

from pathlib import Path

from llama_index import (
    SimpleDirectoryReader,
    VectorStoreIndex,
    ServiceContext,
    set_global_tokenizer,
)
from llama_index.callbacks import CallbackManager, LlamaDebugHandler
from llama_index.llms import LlamaCPP
from llama_index.llms.llama_utils import (
    messages_to_prompt,
    completion_to_prompt,
)
from llama_index.embeddings import HuggingFaceEmbedding

from llama_hub.file.pymu_pdf.base import PyMuPDFReader

# from ctransformers import AutoTokenizer, AutoModelForCausalLM
from transformers import AutoTokenizer

logging.basicConfig(stream=sys.stdout, level=logging.DEBUG)
logging.getLogger().addHandler(logging.StreamHandler(stream=sys.stdout))

llama_debug = LlamaDebugHandler(print_trace_on_end=True)
callback_manager = CallbackManager([llama_debug])

# model = AutoModelForCausalLM.from_pretrained("TheBloke/Llama-2-7B-GGUF", gpu_layers=50)
# tokenizer = AutoTokenizer.from_pretrained(model)
# set_global_tokenizer(tokenizer.encode)
set_global_tokenizer(
    AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-chat-hf", trust_remote_code=True).encode
)

llm = LlamaCPP(
    # You can pass in the URL to a GGML model to download it automatically
    model_url=None,
    # optionally, you can set the path to a pre-downloaded model instead of model_url
    model_path="./models/llama-2-7b-chat.Q4_0.gguf",
    # model_path="./models/llama-2-7b-chat.Q8_0.gguf",
    temperature=0,
    max_new_tokens=1024,
    # llama2 has a context window of 4096 tokens, but we set it lower to allow for some wiggle room
    context_window=4096,
    generate_kwargs={},
    model_kwargs={"n_gpu_layers": 33},
    messages_to_prompt=messages_to_prompt,
    completion_to_prompt=completion_to_prompt,
    verbose=True,
)

embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

service_context = ServiceContext.from_defaults(
  llm=llm,
  chunk_size=1024,
  embed_model=embed_model,
  callback_manager=callback_manager,
)

# loader = PyMuPDFReader()
# documents = loader.load(file_path="./data/ihc.pdf")
documents = SimpleDirectoryReader("data").load_data()

index = VectorStoreIndex.from_documents(documents, service_context=service_context, show_progress=True)

query_engine = index.as_query_engine(streaming=True)
response = query_engine.query("What did the author do growing up?")
# response = query_engine.query("What is the revenue?")
# response = query_engine.query("Give financial highlights")
start_time = time.time()

token_count = 0
for token in response.response_gen:
    print(token, end="")
    token_count += 1

time_elapsed = time.time() - start_time
tokens_per_second = token_count / time_elapsed

print(f"\n\nStreamed output at {tokens_per_second} tokens/s")

num_source_nodes = len(response.source_nodes)
print(f"Number of source nodes: {num_source_nodes}")

for s in response.source_nodes:
    print(f"Node Score: {s.score}")
    print(s.node.metadata)
