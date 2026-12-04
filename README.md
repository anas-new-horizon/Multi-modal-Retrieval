

A RAG pipeline for answering questions from the TAT-DQA dataset. The scope of the project is to benchmark embedding and small-sized/quantized LLM models on their respective retrieval and generation quality performance. 

# Current state 

   The code for the rag pipeline is set up with configurable model selection. 
 
     
## Installation

```bash
git clone <your-repository-url>
cd Multi-modal-Retrieval
uv sync
```

##  Dataset 
 The dataset used is TAT-DQA.
 Download it from here
 Place it under Data/ folder
 The file system should look like :
 
 ```text
 ├── data
  ├── TAT-DQA
   │   ├── dev
   │   ├── tatdqa_dataset_dev.json
   │   ├── tatdqa_dataset_test.json
   │   ├── tatdqa_dataset_test_gold.json
   │   ├── tatdqa_dataset_train.json
   │   ├── tatdqa_docs_dev.zip
   │   ├── tatdqa_docs_test.zip
   │   ├── tatdqa_docs_train.zip
   │   ├── test
   │   └── train
   └── TAT-DQA-20261014T225113Z-1-001.zip
```

## Environment
  Create .env and copy content from toy_env into it. 
  Add your API_keys.

## Model configuration 

Edit models.yaml :
```text

embedding:
  provider: sentence-transformers
  model: sentence-transformers/all-MiniLM-L6-v2

llm:
  provider: huggingface
  model: Qwen/Qwen3-8B
  temperature: 0
  quantization: true

```

| Model Type       | Supported providers                           |
| :--------------- | :-------------------------------------------- |
| Embedding models | Hugging face ( sentence-transformers), Google |
| LLMs             | Ollama, Hugging face, Google                  |

