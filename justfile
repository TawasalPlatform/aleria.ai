all:
  poetry run python ./starter.py

build:
  CMAKE_ARGS="-DLLAMA_CUBLAS=on" poetry run pip install llama-cpp-python --upgrade --force-reinstall --no-cache-dir
