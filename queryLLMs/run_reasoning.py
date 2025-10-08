#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Unified runner for knowledge->QA->reasoning-pipeline.
"""

import os
import re
import sys
import json
import csv
import pickle
import logging
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple, Optional, List

from tqdm import tqdm
from json import JSONDecodeError

# ---------------- Prompts ----------------
ANSWER_FORMAT_EXAMPLE = """
Example1 

Q: Where is Australia located on Earth?
A: Australia is in the Southern Hemisphere, southeast of Asia, between the Indian and Pacific Oceans.

Example2
Q: How does the tilt of the Earth affect seasons?
A: Earth's 23.5° axial tilt causes different hemispheres to receive varying amounts of sunlight throughout the year, resulting in opposite seasons between the Northern and Southern Hemispheres.
"""

KNOWLEDGE_FORMAT_EXAMPLE = """
Example1

Question: If it is currently summer in Australia, what season is it in Canada?
Expected Response (For required knowledge): 
1. Where is Australia located on Earth?
2. Where is Canada located on Earth?
3. What is the geographical relationship between Australia and Canada?
4. How does the tilt of the Earth affect seasons?

Example2

Question: If a lunar eclipse is occurring at midnight on the vernal equinox in Greenwich, England, what date and time is it in Tokyo, Japan, is the eclipse visible there, and what season is it in Sydney, Australia?
Expected Response (For required knowledge): 
1. What is the time difference between Greenwich, England (GMT), and Tokyo, Japan?
2. When it's midnight on the vernal equinox in Greenwich, what is the local date and time in Tokyo?
3. Is a lunar eclipse visible from Tokyo at that specific date and time?
4. What is the significance of the vernal equinox in terms of seasons?
5. How do seasons differ between the Northern and Southern Hemispheres?
6. What season is it in Sydney, Australia, during the vernal equinox?
7. What is the geographical location of Sydney, Australia, in relation to hemispheres?
8. How does Earth's tilt and orbit affect the occurrence of seasons?
9. What are the conditions required for a lunar eclipse to be visible from a particular location?
10. Does the International Date Line affect the date when moving from Greenwich to Tokyo?
"""

REASON_PATH_EXAMPLE = """
Example1

Question: 
If it is currently summer in Australia, what season is it in Canada?

Dict: 
Edeg0: Where is Australia located on Earth?, Node0: Australia in the Southern Hemisphere.;\nEdge1:Where is Canada located on Earth?, Node1: Canada is located in the Northern Hemisphere.;\nEdge2: What is the geographical relationship between Australia and Canada?, Node2: Australia and Canada are in the opposite hemisphere.;\nEdge3: How does the tilt of the Earth affect seasons?, Node3: Opposite hemispheres experience opposite seasons beacuse of the Earth's tilt

You should reason first, and then get the final edge, which is a conclusion sentence: In this example E.g., It is summer in Canada. Then there should be an added: ResultNode and ResultEdge as: [Node xxx, NodeResult, ResultEdge], replace xxx with actual number.

An example output: 
Structure: {[NodeRaw, Node0, Edge0], [NodeRaw, Node1, Edge1], [Node0, Node2, Edge2], [Node1, Node2, Edge2], [Node2, Node3, Edge3], [Node3, NodeResult, ResultEdge]}; ResultEdge: It is summer in Canada.
"""

# ---------------- Robust loaders & normalizers ----------------
def _read_jsonl_to_list(p: Path) -> List[dict]:
    items = []
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except JSONDecodeError:
                continue
    return items

def _flatten_nested_mapping(data: dict) -> List[dict]:
    """
    Supports:
    1) {"Addition": {"1": {...}, "2": {...}}}
    2) {"1": {...}, "2": {...}}  (no top-level category)
    3) Variants with one level of dict-of-dict at arbitrary names (do best-effort extraction of Question/Answer)
    """
    items = []

    def is_sample(d):
        return isinstance(d, dict) and any(k in d for k in ["Question", "question", "text", "prompt", "input"])

    # Case A: top-level key is a category, value is a sub-dict (id -> sample)
    any_category_like = False
    for k, v in data.items():
        if isinstance(v, dict) and any(isinstance(v2, dict) for v2 in v.values()):
            any_category_like = True
            for sid, sample in v.items():
                if isinstance(sample, dict):
                    rec = sample.copy()
                    rec.setdefault("type", k)   # inject category
                    rec.setdefault("id", sid)   # inject id
                    items.append(rec)
    if any_category_like:
        return items

    # Case B: top-level is directly id -> sample
    all_sub_are_samples = all(isinstance(v, dict) for v in data.values())
    if all_sub_are_samples:
        for sid, sample in data.items():
            if isinstance(sample, dict):
                rec = sample.copy()
                rec.setdefault("id", sid)
                items.append(rec)
        return items

    # Fallback: collect all dict values into a list
    for v in data.values():
        if isinstance(v, dict):
            items.append(v)
    return items

def normalize_for_loader(src: Path) -> Path:
    """
    Output a JSON path whose top-level is a list, so DatasetLoader can consume it directly.
    """
    # JSONL / NDJSON
    if src.suffix.lower() in {".jsonl", ".ndjson"}:
        items = _read_jsonl_to_list(src)
        out = src.with_name(src.stem + ".normalized.json")
        out.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        logging.info(f"Normalized JSONL -> list: {out} (items={len(items)})")
        return out

    # Regular JSON
    try:
        with src.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except JSONDecodeError:
        items = _read_jsonl_to_list(src)
        out = src.with_name(src.stem + ".normalized.json")
        out.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        logging.info(f"Normalized (actually JSONL) -> list: {out} (items={len(items)})")
        return out

    # Already list / {"data":[...]}
    if isinstance(data, list):
        return src
    if isinstance(data, dict) and "data" in data and isinstance(data["data"], list):
        return src

    # Other dicts: try to flatten
    if isinstance(data, dict):
        items = _flatten_nested_mapping(data)
        out = src.with_name(src.stem + ".normalized.json")
        out.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
        logging.info(f"Normalized dict->list : {out} (items={len(items)})")
        return out

    # Single item: wrap into a list
    out = src.with_name(src.stem + ".normalized.json")
    out.write_text(json.dumps([data], ensure_ascii=False), encoding="utf-8")
    logging.info(f"Normalized single item -> list: {out} (items=1)")
    return out

# ---------------- Field alias helpers ----------------
FIELD_ALIASES = {
    "id":       ["id", "qid", "qID", "index", "uid", "guid"],
    "type":     ["type", "split", "dataset", "source", "category"],
    "question": ["Question", "question", "text", "prompt", "input"],
    "answer":   ["Answer", "answer", "label", "target", "output"],
}

def _first_key(d: dict, keys: List[str]):
    for k in keys:
        if k in d and d[k] not in (None, ""):
            return d[k]
    return None

def extract_record_fields(rec: dict, idx: int, dataset_name: str):
    """
    Unified extraction of (q_type, q_id, question_txt, answer_opt)
    - if id is missing, use idx
    - if type is missing, use dataset_name
    """
    q_id = _first_key(rec, FIELD_ALIASES["id"])
    if q_id is None:
        q_id = idx
    q_type = _first_key(rec, FIELD_ALIASES["type"]) or dataset_name
    question_txt = _first_key(rec, FIELD_ALIASES["question"])
    answer_opt   = _first_key(rec, FIELD_ALIASES["answer"])
    return q_type, q_id, question_txt, answer_opt

# ---------------- Config & logging ----------------
@dataclass
class Config:
    model_name: str
    dataset: str
    datasets_allowed: Tuple[str, ...] = ("svamp", "asdiv", "boolq_dev", "boolq_train", "gsm8k")
    question_length: int = 5
    temperature: float = 0.7
    max_tokens: int = 2048
    out_root: Path = Path("results/Colm_save")
    data_path_tpl: str = "pre_datasets/output_data/{dataset}.json"
    openai_key_env: str = "OPENAI_API_KEY"
    vllm_model_paths: Dict[str, str] = None
    vllm_download_dir: Optional[str] = None
    cuda_visible_devices: Optional[str] = None

def setup_logging(cfg: Config):
    log_dir = cfg.out_root / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run_{cfg.model_name}_{cfg.dataset}.log"
    logging.basicConfig(
        filename=str(log_path),
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info("===== START RUN =====")

# ---------------- IO helpers ----------------
def ensure_parent(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)

def load_pickle_list(p: Path) -> List[dict]:
    if not p.exists():
        return []
    try:
        with p.open("rb") as f:
            obj = pickle.load(f)
            return obj if isinstance(obj, list) else []
    except Exception:
        logging.exception(f"Failed reading pickle {p}")
        return []

def append_pickle_list(p: Path, item: dict):
    data = load_pickle_list(p)
    data.append(item)
    ensure_parent(p)
    with p.open("wb") as f:
        pickle.dump(data, f)

# ---------------- DatasetLoader ----------------
class DatasetLoader:
    def __init__(self, fp: str, limit: Optional[int] = None):
        self.fp = Path(fp)
        with self.fp.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict) and "data" in data:
            data = data["data"]
        if not isinstance(data, list):
            # Extreme fallback (should rarely happen; normalize ensures list)
            data = [data]
        self.data = data[:limit] if limit is not None else data

    def __iter__(self):
        yield from self.data

# ---------------- Engine (skeleton; keep your original behavior) ----------------
class Engine:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.kind = cfg.model_name
        self.openai_mode = self.kind in ("gpt-4o", "gpt-4o-mini")

        if self.openai_mode:
            import openai
            api_key = os.getenv(cfg.openai_key_env)
            if not api_key:
                # Backward compatibility: read from api.json (optional)
                fallback_json = Path("/scratch/longchao/project/a_formal_proejct/api.json")
                if fallback_json.exists():
                    try:
                        data = json.loads(fallback_json.read_text())
                        api_key = data.get("api_key")
                    except Exception:
                        pass
            if not api_key:
                raise RuntimeError(f"{cfg.openai_key_env} not set and no fallback api.json")
            openai.api_key = api_key
            self.openai = openai
            logging.info(f"Using OpenAI: {self.kind}")
        else:
            if cfg.cuda_visible_devices:
                os.environ["CUDA_VISIBLE_DEVICES"] = cfg.cuda_visible_devices
            from vllm import LLM, SamplingParams

            mp = (cfg.vllm_model_paths or {}).get(self.kind)
            if not mp:
                default_map = {
                    "llama3-8b": "/home/local/ASURITE/longchao/.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/0e9e39f249a16976918f6564b8830bc894c89659",
                    "phi4": "/home/jdai33/.cache/huggingface/hub/models--microsoft--phi-4/snapshots/f957856cd926f9d681b14153374d755dd97e45ed",
                    "DeepSeek-R1-Distill-Llama-70B": "deepseek-ai/DeepSeek-R1-Distill-Llama-70B",
                }
                mp = default_map.get(self.kind)

            vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
            ndev = len([x for x in vis.split(",") if x.strip() != ""]) if vis else 1
            tp_default = 2 if self.kind in ("phi4", "DeepSeek-R1-Distill-Llama-70B") else 1
            if ndev < tp_default:
                logging.warning(f"Insufficient GPUs ({ndev}) for TP={tp_default}; falling back to 1")
                tp_default = 1

            max_len = 16384 if self.kind in ("phi4", "DeepSeek-R1-Distill-Llama-70B") else 20096

            self.llm = LLM(
                model=mp,
                max_model_len=max_len,
                tensor_parallel_size=tp_default,
                gpu_memory_utilization=0.9,
                dtype="half",
                download_dir=cfg.vllm_download_dir,
                enforce_eager=True if self.kind in ("phi4", "DeepSeek-R1-Distill-Llama-70B") else False,
            )
            self.sampling_params = SamplingParams(
                temperature=cfg.temperature, max_tokens=cfg.max_tokens
            )
            self.vllm_sampling_cls = SamplingParams
            logging.info(f"Using vLLM: {self.kind}, TP={tp_default}, max_len={max_len}")

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        if self.openai_mode:
            try:
                if hasattr(self.openai, "chat") and hasattr(self.openai.chat, "completions"):
                    resp = self.openai.chat.completions.create(
                        model=self.kind,
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ]
                    )
                    return resp.choices[0].message.content
                resp = self.openai.ChatCompletion.create(
                    model=self.kind,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ]
                )
                return resp["choices"][0]["message"]["content"]
            except Exception:
                logging.exception("OpenAI chat failed")
                raise
        else:
            try:
                msgs = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ]
                out = self.llm.chat(msgs, sampling_params=self.sampling_params, use_tqdm=False)
                return out[0].outputs[0].text
            except Exception:
                logging.exception("vLLM chat failed")
                raise

# ---------------- Parsers ----------------
STRUCT_RE = re.compile(r"Structure:\s*\{.*?\}", re.DOTALL | re.IGNORECASE)
EDGE_RESULT_RE = re.compile(r"\b(?:EdgeResult|ResultEdge):\s*(.*?)(?:\n|\.|$)", re.IGNORECASE | re.DOTALL)

def extract_structure_and_edge(text: str) -> Tuple[str, str]:
    text = text.strip()
    m1 = STRUCT_RE.search(text)
    structure = m1.group(0) if m1 else ""
    m2 = EDGE_RESULT_RE.search(text)
    edge = f"EdgeResult: {m2.group(1).strip()}" if m2 else ""
    return structure, edge

def extract_numbered_questions(text: str) -> List[str]:
    return re.findall(r"^\d+\.\s*(.+)", text, flags=re.MULTILINE)

def add_qa_from_block(dst: Dict[str, str], qa_block: str) -> Dict[str, str]:
    q, a = "", ""
    for line in qa_block.splitlines():
        if line.startswith("Q:"):
            q = line[2:].strip()
        elif line.startswith("A:"):
            a = line[2:].strip()
    if q and a:
        dst[q] = a
    return dst

def dict_to_pairs_str(d: Dict[str, str]) -> str:
    lines = []
    for i, (q, a) in enumerate(d.items()):
        lines.append(f"Edge{i}: {q}, Node{i}: {a};")
    return "\n".join(lines)

# ---------------- Steps ----------------
def get_knowledge_points(engine: Engine, question: str, example: str) -> str:
    system_prompt = (
        "You are a helpful assistant to do the following: Given a question, "
        "you should reflect and come up with the sufficient knowledge that you need to solve this question. "
        "Two standards: sufficient and concise. And you should respond with numbered points."
    )
    user_prompt = f"Given a question: {question} Please give response by learning the format from the example: {example}."
    return engine.chat(system_prompt, user_prompt)

def get_knowledge_answers(engine: Engine, question: str, example: str) -> str:
    system_prompt = "You are an answering assistant to provide concise answers to a question based on your knowledge."
    user_prompt = f"Given a question: {question} Please give response following the format in the example: {example}."
    return engine.chat(system_prompt, user_prompt)

def get_reasoning_structure(engine: Engine, qa_pairs: Dict[str, str], question: str) -> Tuple[str, str]:
    system_prompt = (
        "You are a reasoning assistant. Given some Edge-Node pairs (representing Q-A pairs), "
        "find a reasoning path that solves the given question. Your response should follow a structured format."
    )
    pair_str = dict_to_pairs_str(qa_pairs)
    user_prompt = (
        "Given a question: " + question +
        " Please learn how it is reasoned from the example: " + REASON_PATH_EXAMPLE +
        ". Now give the reasoning path for " + pair_str
    )
    resp = engine.chat(system_prompt, user_prompt)
    structure, edge = extract_structure_and_edge(resp)
    if not structure:
        structure = resp
    return structure, edge

# ---------------- Saving ----------------
FIELDNAMES = ['id', 'structure_raw', 'info_str', 'string_q_a', 'structure_retrieve', 'response_str']

def save_csv_row(csv_path: Path, row: dict):
    ensure_parent(csv_path)
    exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDNAMES)
        if not exists:
            w.writeheader()
        w.writerow(row)

def save_pkl_row(pkl_path: Path, row: dict):
    append_pickle_list(pkl_path, row)

def collect_processed_prefixes(paths: List[Path]) -> set:
    processed = set()
    for p in paths:
        data = load_pickle_list(p)
        for item in data:
            rid = item.get("id", "")
            if "_" in rid:
                prefix = rid.rsplit("_", 1)[0]
                processed.add(prefix)
    return processed

# ---------------- Main ----------------
def run(cfg: Config):
    setup_logging(cfg)

    data_path = Path(cfg.data_path_tpl.format(dataset=cfg.dataset))
    csv_out = cfg.out_root / f"save_{cfg.model_name}_{cfg.dataset}.csv"
    pkl_out = cfg.out_root / f"save_{cfg.model_name}_{cfg.dataset}.pkl"

    # Merge historical processed prefixes (avoid duplicate work)
    prior_paths = [
        Path(f"results/save/save_{cfg.model_name}_{cfg.dataset}.pkl"),
        Path(f"results/save/save_{cfg.model_name}_{cfg.dataset}_part2.pkl"),
        Path(f"results/save/save_{cfg.model_name}_{cfg.dataset}_part3.pkl"),
        pkl_out,
    ]
    processed_prefixes = collect_processed_prefixes(prior_paths)
    logging.info(f"Merged processed prefixes: {len(processed_prefixes)}")

    engine = Engine(cfg)

    # Key: normalize arbitrary input structures into “list-json”
    norm_path = normalize_for_loader(data_path)
    loader = DatasetLoader(str(norm_path), limit=500)
    records = list(loader)
    logging.info(f"Loaded questions: {len(records)} from {data_path}")

    for idx, rec in enumerate(tqdm(records, desc="questions")):
        try:
            if not isinstance(rec, dict):
                logging.warning(f"Skip non-dict item: {rec}")
                continue

            q_type, q_id, question_txt, _ = extract_record_fields(rec, idx, cfg.dataset)

            if not question_txt:
                logging.warning(f"Skip malformed item (no question): {rec}")
                continue

            prefix = f"{q_type}_{q_id}"
            if prefix in processed_prefixes:
                continue

            # Multiple samples per question
            for i in range(cfg.question_length):
                try:
                    kp = get_knowledge_points(engine, question_txt, KNOWLEDGE_FORMAT_EXAMPLE)
                    sub_questions = extract_numbered_questions(kp)

                    qa_pairs: Dict[str, str] = {}
                    for sq in sub_questions:
                        subq_full = f'Given this context:"{question_txt}" Only answer this sub question: {sq}'
                        ans = get_knowledge_answers(engine, subq_full, ANSWER_FORMAT_EXAMPLE)
                        add_qa_from_block(qa_pairs, ans)

                    structure_raw, edge_result = get_reasoning_structure(engine, qa_pairs, question_txt)
                    string_q_a = dict_to_pairs_str(qa_pairs)

                    row_id = f"{prefix}_{i}"
                    row = {
                        "id": row_id,
                        "structure_raw": structure_raw,
                        "info_str": "",
                        "string_q_a": string_q_a,
                        "structure_retrieve": "",
                        "response_str": edge_result
                    }
                    save_csv_row(csv_out, row)
                    save_pkl_row(pkl_out, row)

                except Exception:
                    logging.exception(f"Inner iteration failed on {prefix}_{i}")
                    continue

            processed_prefixes.add(prefix)

        except Exception:
            logging.exception(f"Failed processing item idx={idx}")
            continue

    logging.info("===== DONE =====")

# ---------------- CLI ----------------
def parse_args():
    parser = argparse.ArgumentParser(description="Run knowledge->QA->reasoning pipeline")
    parser.add_argument("--model", dest="model_name", type=str, default="gpt-4o-mini",
                        choices=["gpt-4o", "gpt-4o-mini", "llama3-8b", "phi4", "DeepSeek-R1-Distill-Llama-70B"])
    parser.add_argument("--dataset", type=str, default="boolq_train",
                        choices=["svamp", "asdiv", "boolq_dev", "boolq_train", "gsm8k"])
    parser.add_argument("--question-length", type=int, default=5)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--out-root", type=str, default="results/save")
    parser.add_argument("--data-path-tpl", type=str, default="pre_datasets/output_data/{dataset}.json")
    parser.add_argument("--cuda-visible-devices", type=str, default=None)
    parser.add_argument("--vllm-download-dir", type=str, default=None)
    parser.add_argument("--vllm-model-paths", type=str, default=None,
                        help="JSON string to override model paths mapping, e.g. '{\"llama3-8b\":\"/path/to/model\"}'")
    return parser.parse_args()

if __name__ == "__main__":
    args = parse_args()

    vllm_map = None
    if args.vllm_model_paths:
        try:
            vllm_map = json.loads(args.vllm_model_paths)
        except Exception:
            print("Failed to parse --vllm-model-paths JSON, ignoring.", file=sys.stderr)

    cfg = Config(
        model_name=args.model_name,
        dataset=args.dataset,
        question_length=args.question_length,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        out_root=Path(args.out_root),
        data_path_tpl=args.data_path_tpl,
        vllm_model_paths=vllm_map,
        vllm_download_dir=args.vllm_download_dir,
        cuda_visible_devices=args.cuda_visible_devices,
    )

    run(cfg)
