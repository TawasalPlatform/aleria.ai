#!/usr/bin/env python3

from llama_cpp import Llama

llm = Llama(
    model_path="./models/llama-2-7b-chat.Q4_0.gguf",
    chat_format="llama-2",
    temperature=0,
    max_new_tokens=256,
    context_window=4096,
    # kwargs to pass to __call__()
    # generate_kwargs={},
    # kwargs to pass to __init__()
    # set to at least 1 to use GPU
    # model_kwargs={"n_gpu_layers": 1},
    # model_kwargs={},
    # transform inputs into Llama2 format
    # messages_to_prompt=messages_to_prompt,
    # completion_to_prompt=completion_to_prompt,
    verbose=True,
)

output = llm(
  "Q: Name the planets in the solar system? A: ", # Prompt
      max_tokens=32, # Generate up to 32 tokens
      stop=["Q:", "\n"], # Stop generating just before the model would generate a new question
      echo=True # Echo the prompt back in the output
)
print(output)
