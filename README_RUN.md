# README (condensed): LLM (text) with graph structure + GNN

This guide covers the minimum steps: install, start/restart, and the standard three-step graph + GNN workflow. The default local model path example is `./Qwen2.5-7B-Instruct`; replace it with your own if different.

## 1. Prerequisites

- Python 3.10+ (virtual environment venv/conda recommended)
- If your pipeline needs them: Spark / Hadoop / Kibana services reachable
- A downloaded local text LLM directory (e.g. `./Qwen2.5-7B-Instruct`)

## 2. Installation

```bash
# Enter the project
cd /path/to/GHL

# Activate environment (choose one)
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
# or: conda create -n ghl python=3.10 -y && conda activate ghl

# Core and text-LLM dependencies
pip install -r requirements.txt
pip install transformers accelerate bitsandbytes

# GNN (PyG) deps — must match your torch/CUDA
# See official install command: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html
```

## 3. Start the LLM service (text)

After saving `scripts/llm_service.py`, run:
```bash
python scripts/llm_service.py
```
Health check:
```bash
curl -X POST http://127.0.0.1:8000/llm_generate -H "Content-Type: application/json" -d '{"prompt":"test"}'
```

Example script (usable as-is):
```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from flask import Flask, request, jsonify
import torch

model_path = r"./Qwen2.5-7B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.float16, device_map="auto")

app = Flask(__name__)

@app.route('/llm_generate', methods=['POST'])
def llm_generate():
    data = request.get_json(force=True)
    prompt = data.get('prompt', '')
    inputs = tokenizer(prompt, return_tensors='pt').to(model.device)
    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=256)
    text = tokenizer.decode(out_ids[0], skip_special_tokens=True)
    return jsonify({"text": text})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)
```

### 3.1 Built-in service `llm_server.py`

Shipped in this repo; OpenAI-compatible API; default port 8000.

- Location: `llm_server.py`
- Configure `model_path` in the file to your local model dir (default: `/root/autodl-fs/Qwen2.5-7B-Instruct`)
- Deps: `pip install transformers accelerate bitsandbytes`
- Run:
```bash
python llm_server.py
```
- Loading policy: try 4-bit (BitsAndBytes), then half-precision `device_map=auto`, else CPU.

API:
- Health:
```bash
curl http://127.0.0.1:8000/health
```
- Chat completion (OpenAI-compatible, `/v1/chat/completions`):
```bash
curl -X POST http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model":"qwen2.5-7b-instruct",
    "messages":[{"role":"user","content":"1+1?"}],
    "temperature":0,
    "max_tokens":16
  }'
```

Tip: If you do not use `torchvision.io`, you may ignore related warnings; to remove them, reinstall a `torchvision` build matching your torch/CUDA.

## 4. Graph structure + GNN (three steps)

1) Build the graph (from dataset → graph and node features)
```bash
python util/graph_build.py \
  --bug_json /path/to/your_clean.json \
  --out_dir /path/to/graph_out \
  --topn 10
```
Check outputs:
```bash
ls /path/to/graph_out
# Expect: report_id_map.json component_id_map.json version_id_map.json node_features.npy edges.npy
```

2) Train (unsupervised GraphSAGE → report-level graph vectors)
```bash
python util/graph_sage_train.py \
  --graph_dir /path/to/graph_out \
  --hidden_dim 128 --layers 2 --epochs 10 --lr 1e-3 --batch_size 1024
```
Check outputs:
```bash
ls /path/to/graph_out
# Expect new: graph_emb.npy
```

3) Use (load graph vectors in your retrieval/inference and fuse with text)
- Graph vectors: `/path/to/graph_out/graph_emb.npy`
- Fusion module: `model/gnn_module.py` (GraphSAGE/GAT + adaptive gating / cross-attention)

> For the legacy experiment flow:
```bash
python experiments/sabd.py -F experiments with json_parameters/ghl_bd_spark_ablation_graph_mining.json "recall_rate.window=365"
```
(Ensure JSON data sources/paths and Spark/Hadoop env vars are set.)

## 5. Restart

LLM service:
```bash
# Free port 8000 (Linux)
lsof -ti:8000 | xargs -r kill -9
# Restart
python scripts/llm_service.py
```

Long jobs (train/experiments):
```bash
# Example: stop sabd (Linux)
pgrep -f "experiments/sabd.py" | xargs -r kill -9
# Restart (legacy flow)
python experiments/sabd.py -F experiments with json_parameters/ghl_bd_spark_ablation_graph_mining.json "recall_rate.window=365"
```

## 6. File roles (graph + GNN)

- `util/graph_build.py`: build graph and node features → `--out_dir`.
- `util/graph_sage_train.py`: unsupervised GraphSAGE → `graph_emb.npy`.
- `model/gnn_module.py`: GNN + fusion (graph and text vectors).

## 7. FAQ

- Port in use: free the port, then restart the LLM (see “Restart”).
- OOM: lower `max_new_tokens`, or use `bfloat16`/CPU (slower).
- PyG install fails: use the PyG command matching your torch/CUDA (see official docs).
- Spark/Hadoop path/permission errors: check `SPARK_HOME`, `HADOOP_HOME`, and paths in JSON.

## 8. Version check

```bash
python -V
python -c "import torch; print(torch.__version__)"
pip list | sed -n '1,120p' | head -n 120
```

## 9. LLM reranking (`util/llm_rerank.py`)

Reranks with a local LLM on top of SABD and fuses scores for duplicate bug retrieval.

Requires: local LLM running (Section 3, default port 8000).

- Location: `util/llm_rerank.py`
- Entry: `build_llm_reranker(bug_db, api_base, model_name="qwen2.5-7b-instruct", fusion_weight=0.5, topn=50, ...)`
- Endpoint: `{api_base}/chat/completions` (OpenAI-compatible)

Minimal integration (with your existing `bug_db` and `scorer`):
```python
# Ensure: python scripts/llm_service.py is running
from util.llm_rerank import build_llm_reranker

api_base = "http://127.0.0.1:8000"
model_name = "qwen2.5-7b-instruct"   # same as llm_server

rerank = build_llm_reranker(
    bug_db=bugDB,                 # same bug DB object as SABD
    api_base=api_base,
    model_name=model_name,
    fusion_weight=0.5,            # 0~1, higher = trust LLM more
    topn=50,                      # candidates sent to LLM
    timeout_s=30.0,
    fusion_mode="score",         # or "rank" (often more robust)
    gating_threshold=0.15,        # scores near 0.5 (uncertain) are dropped
    use_bm25_prior=False,         # optional prior
    use_rrf=False,                # optional RRF fusion
    diversify_tail=False,         # optional long-tail diversity
    special_token_boost=False,    # optional token weighting
    auto_mode=False,              # auto fusion/mode
    prompt_style="simple",       # or "rich"
)

anchor_id = "12345"
candidates = ["20001","20002","20003"]
# scorer: SABD scorer with .score(anchor_id, candidates)
ranked = rerank(anchor_id, candidates, scorer)
print(ranked[:10])  # [(cid, score), ...] sorted by final score
```

Connectivity check:
```bash
curl -X POST http://127.0.0.1:8000/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen2.5-7b-instruct","messages":[{"role":"user","content":"1+1=?"}],"temperature":0,"max_tokens":8}'
```

Parameter hints:
- Recall-oriented: `fusion_weight=0.3~0.5`, `fusion_mode="rank"`, `topn=100`
- Precision-oriented: `fusion_weight=0.5~0.7`, `fusion_mode="score"`, `prompt_style="rich"`
- Cost-limited: lower `topn` and `timeout_s`, or raise `gating_threshold` to skip more

## 9.5 Original paper (SABD) pipeline (optional; reproduce before this project)

Commands from the original workflow; paths use Mozilla as an example—replace with your data.

```bash
# 1) Create dataset splits
python data/create_dataset_our_methodology_json.py \
  --database mozilla \
  --bug_data ../dataset/mozilla/mozilla.json \
  --training ../dataset/mozilla/training_split_mozilla.txt \
  --validation ../dataset/mozilla/validation_mozilla.txt \
  --test ../dataset/mozilla/test_mozilla.txt \
  --date="2020/01/01" --no_tree --dev_perc=0.05

# 2) Clean data (soft)
python data/clean_data.py \
  --bug_dataset ../dataset/mozilla/mozilla.json \
  --output ../dataset/mozilla/mozilla_soft_clean.json \
  --fields short_desc description \
  --type soft --rm_punc --lower_case --rm_number --stop_words --stem --rm_char

# 3) Generate pairs (train + val)
python data/generate_pairs_triplets.py --bug_data ../dataset/mozilla/mozilla.json --dataset ../dataset/mozilla/training_split_mozilla.txt --n 1 --type random
python data/generate_pairs_triplets.py --bug_data ../dataset/mozilla/mozilla.json --dataset ../dataset/mozilla/validation_mozilla.txt --n 1 --type random

# 4) Merge train and validation
python util/join_training_validation.py \
  -ts ../dataset/mozilla/training_split_mozilla.txt \
  -tsp ../dataset/mozilla/training_split_mozilla_pairs_random_1.txt \
  -v ../dataset/mozilla/validation_mozilla.txt \
  -vp ../dataset/mozilla/validation_mozilla_pairs_random_1.txt \
  -t ../dataset/mozilla/training_mozilla.txt \
  -tp ../dataset/mozilla/training_mozilla_pairs_random_1.txt

# 5) Categorical lexicon
python data/generate_categorical_lexicon.py --bug_data ../dataset/mozilla/mozilla.json -o ../dataset/mozilla/categorical_lexicons.json

# 6) GloVe corpus text
python util/create_dataset_word_embedding_json.py \
  --training ../dataset/mozilla/training_split_mozilla.txt \
  --bug_database ../dataset/mozilla/mozilla.json \
  --output word_embedding/mozilla/mozilla_soft_clean.txt \
  --clean_type soft --rm_punc --lower_case --rm_number --stop_words --stem --rm_char

# 7) Train GloVe (run under glove/, edit demo.sh for your data)
# ./glove/demo.sh

# 8) Merge word vectors
python util/merge_wv_files.py \
  --main word_embedding/glove.42B.300d.txt \
  --aux word_embedding/mozilla/glove_300d_mozilla.txt \
  --output word_embedding/mozilla/glove_42B_300d_mozilla_soft.txt

# 9) Text → binary vectors
python data/transform_glove_binary.py \
  ../word_embedding/mozilla/glove_42B_300d_mozilla_soft.txt \
  ../word_embedding/mozilla/glove_42B_300d_mozilla_soft.npy \
  ../word_embedding/mozilla/glove_42B_300d_mozilla_soft.lxc \
  -db ../dataset/mozilla/mozilla_soft_clean.json -tk white_space -filters TransformLowerCaseFilter

# 10) Run SABD and Siamese Pair (example)
CUDA_VISIBLE_DEVICES=0 python experiments/sabd.py -F ../experiments with ../json_parameters/sabd_mozilla.json "recall_rate.window=365"
CUDA_VISIBLE_DEVICES=0 python experiments/siamese_pairs.py -F ../experiments with ../json_parameters/pair_mozilla.json "recall_rate.window=365"
```

## 10. Run command for this project

```bash
python experiments/sabd.py -F experiments with json_parameters/ghl_bd_spark_ablation_graph_mining.json "recall_rate.window=365"
```
