

A RAG pipeline for answering questions from the TAT-DQA dataset. The scope of the project is to benchmark embedding and small-sized/quantized LLM models on their respective retrieval and generation quality performance. 

# Current state 

   The code for the rag pipeline is set up with configurable model selection. 

## Architecture

Architecture overview : 
```mermaid
graph LR
    1["Embedding & LLM slection"] --> 2["Data ingestion"]
    2 --> 3["Retrieval & answer generation"]
```
Embedding & LLM slection :
```mermaid
graph LR
        Env(["Load .env"]) --> LLM["Create LLM"]
        Env --> Embedder["Create Embedder"]
        Cfg(["Load Model Config"]) --> LLM
        Cfg --> Embedder
```
Data ingestion :
```mermaid
graph LR
        Data[("TAT-DQA JSON Data")] --> Docs["JSON to Documents"]
        Docs --> Index[("Embeddings & Index")]
        Embedder["Embedder"] -->Index         
```
Retrieval & Answer generation :
```mermaid
graph LR
        Q(["Query"]) --> search["Search Algorithm"]
        db[("Vector database")] --> search
        search --> top[["Top K candidates"]]
        Q --> prompt[["Prompt"]]
        top --> prompt
        prompt --> LLM["LLM"]
        LLM --> PA[["Predicted Answer"]]
        GD[("Golden Dataset")] --> GT[["Ground Truth"]]
        GT --> answer[["Final Output"]]
        PA --> answer
```   
The comprehensive architecture : 

```mermaid
graph TD
    subgraph Config["1. Embedding & LLM Selection"]
        direction LR
        Env(["Load .env"]) --> LLM["Create LLM"]
        Env --> Embedder["Create Embedder"]
        Cfg(["Load Model Config"]) --> LLM
        Cfg --> Embedder
    end

    subgraph Ingestion["2. Data Ingestion"]
        direction LR
        Data[("TAT-DQA JSON Data")] --> Docs["JSON to Documents"]
        Docs --> Index[("Vector DB / Embeddings & Index")]
        Embedder -.->|"embeds"| Index
    end

    subgraph Retrieval["3. Retrieval & Answer Generation"]
        direction LR
        Q(["Query"]) --> Search["Search Algorithm"]
        Index -.-> |"Vector db"| Search
        Search --> TopK[["Top-K Candidates"]]
        Q --> Prompt[["Prompt"]]
        TopK --> Prompt
        LLM-.-> |"LLM"| AI(["LLM"])
        Prompt --> AI
        AI --> PA[["Predicted Answer"]]
        GD[("Golden Dataset")] --> GT[["Ground Truth"]]
        PA --> Output(["Final Output"])
        GT --> Output
    end
```

     
## Installation

```bash
git clone https://github.com/anas-new-horizon/Multi-modal-Retrieval.git
cd Multi-modal-Retrieval
uv sync
```

##  Dataset 
 The dataset used is [TAT-DQA](https://github.com/NExTplusplus/TAT-DQA).
 Download it [here](https://drive.google.com/drive/folders/1SGpZyRWqycMd_dZim1ygvWhl5KdJYDR2)
 
 Create data/ folder and Place the dataset under it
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

## Running
  Run the example question-answer pipeline:

```bash
   uv run python -m multi_modal_retrieval.question_answer
```

The vector database is stored in .chroma/"embedding-model"/.
It is created automatically when the pipeline starts.

