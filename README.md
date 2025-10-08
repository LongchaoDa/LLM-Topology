# LLM-Topology: Topology-based Uncertainty of LLM Explanations

**Topo-UQ** is a framework that elicits **reasoning topologies** from LLM explanations and quantifies uncertainty by combining **semantic similarity** and **graph-structure variance** (via a graph-edit–style distance). It also measures **redundancy**—how much of an LLM’s reasoning is actually on a valid path to the final answer.

This repository provides:
- A unified pipeline to extract **knowledge → sub-Q/A → reasoning topology → final answer**.
- Utilities and notebooks to compute **Reason-GED** (our topology+semantic distance), visualize graphs, and evaluate **faithfulness** as a ground truth for uncertainty.

---


### Key Components

- **`run_reasoning.py` (core runner)**  
  Unified pipeline:
  1) **Knowledge reflection** → numbered sub-questions  
  2) **Self-answering** each sub-question → `(Edge_i, Node_i)` pairs  
  3) **Reasoning topology** construction → final conclusion (**ResultEdge**)  
  Persample metadata is saved to **CSV**/**PKL** for analysis/visualization.

- **`queryLLMs/dataloader.py`**  
  Minimal loader for `{type -> {id -> {Question, Answer}}}` JSON with optional proportional sampling.

- **`analysis/visualizeStructure.ipynb`**  
  Parse and visualize the saved topologies.

- **`graph_sim/graph_similarity.py`** & **`graph_sim/graph_uncertainty.ipynb`**  
  Reason-GED implementations and demonstrations (semantic costs + structural edit costs) and aggregation to uncertainty.

- **`analysis/faithfulniss.ipynb`**  
  Early-answering–style **faithfulness** probing to identify which steps are necessary/faithful vs. spurious; used as ground truth to validate uncertainty measures.

- **`pre_datasets/data_preprocess.py`**  
  Convert **`pre_datasets/origin_data/`** → **`pre_datasets/output_data/`** (normalized format consumed by the runner).

---

## Installation

> Python 3.9+ recommended.

```bash
# (optional) create a virtual environment
python -m venv .venv
source .venv/bin/activate

# install deps (example baseline)
pip install tqdm transformers vllm "openai>=0.28.0" networkx scikit-learn pandas numpy
```

## Model Backends

This project supports both **OpenAI-hosted** and **local vLLM-based** models.

---

### 🧠 OpenAI Models

Supported models:
- `gpt-4o`
- `gpt-4o-mini`

Set your API key:
```bash
export OPENAI_API_KEY=sk-xxxxxxxx

```

Or, alternatively, place an `api.json` file in the repository root:
```bash
{
  "api_key": "sk-xxxxxxxx"
}
```

No further configuration is needed; `run_reasoning.py` automatically reads the key.

### 💻 Local vLLM Models

This project can run fully **locally** with GPU acceleration via **vLLM**.

**Supported local model aliases**
- `llama3-8b`
- `phi4`
- `DeepSeek-R1-Distill-Llama-70B`

**Requirements**
- CUDA-compatible PyTorch
- `vllm` installed

```bash
# create & activate an environment (optional)
python -m venv .venv
source .venv/bin/activate

# install vLLM and common deps
pip install vllm torch --extra-index-url https://download.pytorch.org/whl/cu121
pip install tqdm transformers pandas numpy

```

**Run with a local model (example)**

```bash
# Select GPUs if you have more than one (optional)
export CUDA_VISIBLE_DEVICES=0,1

python run_reasoning.py \
  --model llama3-8b \
  --dataset gsm8k \
  --question-length 5 \
  --temperature 0.7 \
  --max-tokens 2048 \
  --out-root results/save \
  --data-path-tpl pre_datasets/output_data/{dataset}.json \
  --vllm-download-dir ~/.cache/vllm \
  --vllm-model-paths '{"llama3-8b":"/abs/path/to/Meta-Llama-3.1-8B-Instruct"}'
```


**Another local example (Phi-4 on BoolQ):**
```bash
python run_reasoning.py \
  --model phi4 \
  --dataset boolq_train \
  --question-length 5 \
  --temperature 0.7 \
  --max-tokens 2048 \
  --out-root results/save \
  --data-path-tpl pre_datasets/output_data/{dataset}.json \
  --vllm-download-dir ~/.cache/vllm \
  --vllm-model-paths '{"phi4":"/abs/path/to/microsoft/phi-4"}'
  ```

  **Notes**
- Adjust `CUDA_VISIBLE_DEVICES` to pick specific GPUs (e.g., `export CUDA_VISIBLE_DEVICES=0`).
- If you encounter OOM errors, lower `--max-tokens` or `--question-length`.
- Use `--vllm-model-paths` to map model aliases to your local checkpoints.

---

## Datasets

All datasets are stored in:
`officialrelease/LLM-Topology/datasets/`

This folder includes both **raw** and **processed** formats:

- `origin_data/`: unprocessed raw data  
- `output_data/`: normalized format ready for reasoning pipeline  

You can regenerate the processed data using:
```bash
python pre_datasets/data_preprocess.py
```

Each dataset (e.g., BoolQ, GSM8K, SVAMP, ASDiv) will be output as:

```bash
pre_datasets/output_data/{dataset}.json
```


## Pipeline Overview

The main reasoning pipeline is implemented in run_reasoning.py, which automates the following steps:

Knowledge Reflection – model identifies what knowledge is needed to solve the question

Sub-Question Answering – model answers each knowledge component individually

Reasoning Topology Construction – generates structured (Edge, Node) pairs representing the reasoning flow

Final Answer Extraction – concludes with a ResultEdge summarizing the final reasoning outcome

Data Storage – all results are saved into `.csv` and `.pkl` for later analysis and visualization


Example run:

```bash
python run_reasoning.py \
  --model gpt-4o-mini \
  --dataset boolq_train \
  --question-length 5 \
  --temperature 0.7 \
  --max-tokens 2048 \
  --out-root results/save \
  --data-path-tpl pre_datasets/output_data/{dataset}.json
```

## Visualization

To visualize reasoning structures, open:

```bash
analysis/visualizeStructure.ipynb
```

This notebook parses saved .pkl or .csv files and reconstructs the reasoning topology, where:

- Nodes (Node_i) represent sub-question answers

- Edges (Edge_i) represent dependencies or logical transitions

- ResultEdge summarizes the final conclusion

The visualization helps you understand the logical reasoning topology that the model followed.



## Graph Uncertainty (Reason-GED)

Uncertainty across multiple reasoning paths is computed using **Reason-GED**, a hybrid distance that combines **semantic substitution costs** (for node/edge texts) with **structural edit costs** (insert/delete/mismatch in the reasoning topology).

**Steps (end-to-end)**

1. **Generate multiple traces per question**
   Use `run_reasoning.py` with `--question-length L` (e.g., 5–10). This produces `save_{MODEL}_{DATASET}.(csv|pkl)` under `results/save/`.

2. **Open the notebook**
   `graph_sim/graph_uncertainty.ipynb`
   (A minimal two-graph demo is in `graph_sim/example_uq_pipline.ipynb`.)

3. **Point the notebook to your outputs**

   * `INPUT_PKL = results/save/save_{MODEL}_{DATASET}.pkl`
   * Optionally also load the CSV (same basename) for quick inspection.

4. **Configure embeddings (semantic component)**

   * Default: cosine similarity over a sentence embedding model (e.g., `text-embedding` or HF encoder).
   * You can swap the encoder in one cell to match your environment (HF vs OpenAI).
   * Cache embeddings to avoid recomputation across runs.

5. **Compute pairwise distances**

   * For each question, collect its L traces (graphs).
   * Compute an **L×L** distance matrix using `graph_sim/graph_similarity.py` primitives.
   * Aggregate (mean/variance/percentile) → **uncertainty score** for that question.

6. **Export aggregated results**

   * Save per-question uncertainty to `results/uq/uq_{MODEL}_{DATASET}.csv`.
   * (Optional) Save distance matrices per question to `results/uq/mats/{qid}.npy` for further analysis.

---

### What the notebook actually runs (outline)

* **Load traces**: read `string_q_a` to build graphs

  * Nodes: `Node_i` (short text answers)
  * Edges: `Edge_i` (dependency sub-questions)
  * Result: `ResultEdge` (final conclusion)
* **Normalize text**: lowercase, strip punctuation (configurable)
* **Embed** node/edge texts → vectors
* **Distance between two graphs**:

  * **Substitution** (node↔node, edge↔edge): `1 - cosine_similarity(vec_a, vec_b)`
  * **Insertion/Deletion**: fixed penalties (tunable)
  * **Assignment**: Hungarian matching to find min-cost alignment
  * **GED** = α·(node_costs) + β·(edge_costs) + γ·(ins/del penalties)
* **Aggregate** over L traces:

  * `uncertainty(q) = mean(GEDs(q))` or `var(GEDs(q))` (you choose; both are provided)

---

### Key hyperparameters (you’ll see them at the top of the notebook)

* `ALPHA_NODE` (default 1.0): weight for node substitution costs
* `BETA_EDGE` (default 1.0): weight for edge substitution costs
* `C_INS_NODE`, `C_DEL_NODE` (default 0.5 ~ 1.0): node insertion/deletion penalties
* `C_INS_EDGE`, `C_DEL_EDGE` (default 0.5 ~ 1.0): edge insertion/deletion penalties
* `EMB_NAME` or `EMB_BACKEND`: which encoder to use (HF or OpenAI)
* `AGGREGATOR`: `mean` | `median` | `var` | `p95` for uncertainty
* `NORMALIZE_TEXT`: True/False (lowercase, strip punctuation)
* `MATCHING`: `hungarian` (default)

> Tip: Start with symmetric settings (`ALPHA_NODE=BETA_EDGE=1.0`) and insertion/deletion penalties around 0.7. Then tune to your dataset’s length/verbosity.

---

### Batch mode (optional)

If you want to run the uncertainty computation **without** opening the notebook:

```bash
python - << 'PY'
import pickle, json, numpy as np
from pathlib import Path
from graph_sim.graph_similarity import reason_ged_matrix_for_question_group

INPUT = Path("results/save/save_gpt-4o-mini_boolq_train.pkl")
OUT   = Path("results/uq/uq_gpt-4o-mini_boolq_train.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

# hyperparams
alpha_node = 1.0
beta_edge  = 1.0
c_ins_node = 0.7
c_del_node = 0.7
c_ins_edge = 0.7
c_del_edge = 0.7

# load all rows
rows = pickle.load(open(INPUT, "rb"))

# group by prefix: {type}_{qid}
from collections import defaultdict
groups = defaultdict(list)
for r in rows:
    rid = r["id"]
    prefix = rid.rsplit("_", 1)[0]
    groups[prefix].append(r)

def str_to_graph(r):
    # parse "Edgei: <subQ>, Nodei: <subA>;" lines
    lines = [ln.strip() for ln in r["string_q_a"].split(";") if ln.strip()]
    nodes, edges = [], []
    for ln in lines:
        # naive parse; the notebook has robust parsing
        try:
            q = ln.split("Edge",1)[1].split(":",1)[1].split(", Node",1)[0].strip()
            a = ln.split(", Node",1)[1].strip()
            nodes.append(a)
            edges.append(q)
        except Exception:
            pass
    return {"nodes": nodes, "edges": edges, "result": r.get("response_str","")}

out_lines = ["qid,uncertainty_mean,uncertainty_var,count"]
for qid, items in groups.items():
    graphs = [str_to_graph(r) for r in items]
    if len(graphs) < 2:
        continue
    D = reason_ged_matrix_for_question_group(
        graphs,
        alpha_node=alpha_node, beta_edge=beta_edge,
        c_ins_node=c_ins_node, c_del_node=c_del_node,
        c_ins_edge=c_ins_edge, c_del_edge=c_del_edge,
        embed_backend="hf",  # or "openai"
        normalize_text=True
    )
    # upper triangle (excluding diag)
    tri = D[np.triu_indices(D.shape[0], k=1)]
    out_lines.append(f"{qid},{tri.mean():.6f},{tri.var():.6f},{len(graphs)}")

OUT.write_text("\n".join(out_lines))
print(f"Wrote {OUT}")
PY
```

This lightweight script mirrors the notebook’s core logic: it builds per-question graphs, computes a pairwise Reason-GED matrix, and writes mean/variance uncertainty.

---

### Minimal “from-scratch” API example (two graphs)

```python
from graph_sim.graph_similarity import reason_ged
# two small toy graphs (nodes=text answers, edges=sub-questions)
g1 = {"nodes": ["australia southern hemisphere", "opposite seasons"], 
      "edges": ["where is australia", "effect of earth tilt"], 
      "result": "it is winter in canada"}
g2 = {"nodes": ["australia in south hemi", "tilt causes opposite seasons"],
      "edges": ["australia location", "tilt on seasons"],
      "result": "canada is in winter"}

dist = reason_ged(g1, g2,
                  alpha_node=1.0, beta_edge=1.0,
                  c_ins_node=0.7, c_del_node=0.7,
                  c_ins_edge=0.7, c_del_edge=0.7,
                  embed_backend="hf", normalize_text=True)
print("Reason-GED:", dist)
```

---

### Outputs you should expect

* **Per-question uncertainty CSV**: `results/uq/uq_{MODEL}_{DATASET}.csv`

  * Columns: `qid, uncertainty_mean, uncertainty_var, count`
* **(Optional) Distance matrices**: `results/uq/mats/{qid}.npy`
* **Diagnostics** (if running notebook):

  * Heatmaps of L×L distances
  * Scatter plots: uncertainty vs. accuracy/faithfulness

---

### Practical tips

* **L (number of traces)**: 5–10 balances cost and stability.
* **Text normalization** helps reduce noise (especially across paraphrases).
* **Embedding backend**: choose one and stay consistent when comparing models.
* **Penalty tuning**:

  * If your graphs have very different sizes, bump insertion/deletion penalties.
  * If semantics vary a lot (paraphrases), lower substitution costs’ weight (reduce `ALPHA_NODE`/`BETA_EDGE`) to let structure matter more.
* **Caching embeddings** is the #1 speedup; enable it in the notebook.

---

### Next step: Validate with Faithfulness

After you compute uncertainty, move to `analysis/faithfulniss.ipynb` to:

* Estimate faithfulness per question (Early Answering probes).
* Merge with Reason-GED uncertainty CSV.
* Compute correlation (Spearman/Pearson) and plot calibration curves.
  Expectation: **higher faithfulness ↔ lower uncertainty** (negative correlation).


## Citation

If you use this repository, please cite:

```bibtex
@inproceedings{
da2025understanding,
title={Understanding the Uncertainty of {LLM} Explanations: A Perspective Based on Reasoning Topology},
author={Longchao Da and Xiaoou Liu and Jiaxin Dai and Lu Cheng and Yaqing Wang and Hua Wei},
booktitle={Second Conference on Language Modeling},
year={2025},
url={https://openreview.net/forum?id=p4wZfBFgyI}
}
