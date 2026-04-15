from __future__ import annotations

import concurrent.futures
import os
import re
from typing import Any

import torch
from accelerate.utils.offload import json
from openai import OpenAI
from sentence_transformers import SentenceTransformer, util

embed_model = SentenceTransformer("abhinand/MedEmbed-large-v0.1", trust_remote_code=True)

# Reward component weights (must sum to 1.0 when combined with format_weight)
ACCURACY_LLM_WEIGHT = 0.575
ACCURACY_EMBED_WEIGHT = 0.375
MODALITY_WEIGHT = 0.05

# Symbols that indicate a garbage answer
INVALID_SYMBOLS = ("__", ":", "?")

def cut_thinking(response: str) -> str:
    idx = response.find("</think>")
    if idx == -1:
        return response
    return response[idx+len("</think>"):]

_TAG_WS_RE = re.compile(r"\s*(<|>|/)\s*")
_FORMAT_FULLMATCH = re.compile(
    r"<thinking>.*?</thinking>\s*<answer>.*?</answer>", re.DOTALL
)
_ANSWER_BLOCK = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)

EMBED_SIM_THRESHOLD = 0.8


def format_reward(predict: str) -> float:
    """Checks if the response follows the <thinking>...</thinking><answer>...</answer> format."""
    idx = predict.find("<thinking>")
    if idx == -1:
        return 0.0

    predict_new = predict[idx:].strip()
    return 1.0 if _FORMAT_FULLMATCH.fullmatch(predict_new) else 0.0


def create_prompt(predict: str, ground_truth: str) -> str:
    return f"""You are a helpful assistant.
Given a predicted answer and the ground truth answer, respond with exactly "YES" if the content matches, otherwise respond with "NO".
Start your response with "YES" or "NO" in uppercase.

Predicted:{predict}
Ground Truth:{ground_truth}
"""


_judge_client: OpenAI | None = None


def _openai_judge_client() -> OpenAI:
    """Lazy client for any OpenAI-compatible server (vLLM, LiteLLM, OpenAI, etc.)."""
    global _judge_client
    if _judge_client is None:
        base_url = (
            os.getenv("MEDICAL_REWARD_OPENAI_BASE_URL")
            or os.getenv("OPENAI_BASE_URL", "-")
        ).rstrip("/")
        api_key = os.getenv("MEDICAL_REWARD_OPENAI_API_KEY") or os.getenv(
            "OPENAI_API_KEY", "EMPTY"
        )
        _judge_client = OpenAI(base_url=base_url, api_key=api_key)
        print(f"Using Judge Server: {base_url}")
    return _judge_client


def chat_with_openai(
    prompt: str,
    model: str | None = None,
) -> str:
    """Send a prompt via the OpenAI Chat Completions API (OpenAPI-compatible servers)."""
    resolved_model = model or os.getenv(
        "MEDICAL_REWARD_JUDGE_MODEL", "Qwen/Qwen3-4B-Instruct-2507"
    )
    client = _openai_judge_client()
    extra = os.getenv("MEDICAL_REWARD_OPENAI_EXTRA_BODY")
    kwargs: dict = {
        "model": resolved_model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": 4,
        "temperature": 0.0,
        "top_p": 1.0,
    }
    if extra is None:
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    elif extra.strip().lower() not in ("", "none", "{}"):
        kwargs["extra_body"] = json.loads(extra)

    completion = client.chat.completions.create(**kwargs)
    msg = completion.choices[0].message
    return (msg.content or "").strip()



def llm_answer_match(predict: str, ground_truth: str) -> float:
    """Use OpenAI chat API to ask yes/no if answers match."""
    prompt = create_prompt(predict, ground_truth)
    try:
        reply = chat_with_openai(prompt)
        return 1.0 if "YES" in reply.strip().upper() else 0.0
    except Exception as e:
        print(f"LLM API error: {e}")
        return 0.0


def _extract_answer(predict: str, ground_truth: str) -> tuple[str, str]:
    """Extract the predicted answer from <answer> tags and clean up ground truth."""
    content_match = _ANSWER_BLOCK.search(predict)
    given_answer = content_match.group(1).strip() if content_match else predict.strip()
    given_answer = given_answer.strip(".")

    gt_core = ground_truth.split(">", maxsplit=1)[1].strip()
    gt_core = gt_core.strip(".")

    return given_answer, gt_core


def _is_invalid_answer(answer: str) -> bool:
    """Check if an answer is empty, too short, or contains invalid symbols."""
    if answer == "" or len(answer) == 1:
        return True
    return any(symbol in answer for symbol in INVALID_SYMBOLS)


def accuracy_reward_llm(predict: str, ground_truth: str) -> float:
    """Score accuracy by asking an LLM judge if the answer matches."""
    try:
        given_answer, ground_truth = _extract_answer(predict, ground_truth)

        if _is_invalid_answer(given_answer):
            return 0.0

        if given_answer == ground_truth:
            return 1.0

        return llm_answer_match(given_answer, ground_truth)
    except Exception:
        return 0.0


def accuracy_reward_embed(predict: str, ground_truth: str, threshold: float = EMBED_SIM_THRESHOLD) -> float:
    """Score accuracy using embedding cosine similarity."""
    try:
        given_answer, gt_core = _extract_answer(predict, ground_truth)

        if _is_invalid_answer(given_answer):
            return 0.0

        if given_answer == gt_core:
            return 1.0

        embeddings = embed_model.encode([given_answer, gt_core], convert_to_tensor=True)
        similarity = util.pytorch_cos_sim(embeddings[0], embeddings[1]).item()
        return float(similarity >= threshold)
    except Exception:
        return 0.0


def modality_reward(predict: str, ground_truth: str) -> float:
    """Reward for correctly predicting the image modality (before the <thinking> tag)."""
    idx = predict.find("<thinking>")
    if idx == -1:
        return 0.0

    predict_modality = predict[:idx].strip()
    ground_truth_modality = ground_truth.split(">", maxsplit=1)[0] + ">"

    return 1.0 if predict_modality.upper() == ground_truth_modality.upper() else 0.0


def _llm_judge_batch(given_answers: list[str], gt_answers: list[str]) -> list[float]:
    """Run LLM judges in parallel to hide HTTP latency."""
    n = len(given_answers)
    if n == 0:
        return []

    max_workers = int(os.getenv("MEDICAL_REWARD_LLM_MAX_WORKERS", "8"))
    max_workers = max(1, min(max_workers, n))

    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(llm_answer_match, given_answers, gt_answers))


def _embed_match_batch(
    given_answers: list[str], gt_answers: list[str], threshold: float
) -> list[float]:
    """One encoder forward for many (pred, ref) pairs."""
    if not given_answers:
        return []
    flat: list[str] = []
    for g, t in zip(given_answers, gt_answers):
        flat.append(g)
        flat.append(t)
    try:
        emb = embed_model.encode(
            flat, convert_to_tensor=True, show_progress_bar=False
        )
    except Exception:
        out: list[float] = []
        for g, t in zip(given_answers, gt_answers):
            try:
                e = embed_model.encode([g, t], convert_to_tensor=True)
                s = util.pytorch_cos_sim(e[0], e[1]).item()
                out.append(float(s >= threshold))
            except Exception:
                out.append(0.0)
        return out
    # Pairs are interleaved: [g0,t0,g1,t1,...]
    a = emb[0::2]
    b = emb[1::2]
    sims = torch.nn.functional.cosine_similarity(a, b, dim=1)
    return (sims >= threshold).float().tolist()


def compute_score(
    reward_inputs: list[dict[str, Any]], format_weight: float = 0.1
) -> list[dict[str, float]]:
    if not isinstance(reward_inputs, list):
        raise ValueError("Please use `reward_type=batch` for math reward function.")

    content_weight = 1 - format_weight
    n = len(reward_inputs)
    if n == 0:
        return []

    format_scores: list[float] = []
    modality_scores: list[float] = []
    # accuracy scores default; filled for rows that need model calls
    llm_scores = [0.0] * n
    embed_scores = [0.0] * n
    infer_idx: list[int] = []
    infer_givens: list[str] = []
    infer_gts: list[str] = []

    for i, reward_input in enumerate(reward_inputs):
        response = cut_thinking(reward_input["response"])
        predict = _TAG_WS_RE.sub(r"\1", response) # we cut the default think process in qwen3.5
        ground_truth = reward_input["ground_truth"]

        format_scores.append(format_reward(predict))
        modality_scores.append(modality_reward(predict, ground_truth))

        try:
            given_answer, gt_core = _extract_answer(predict, ground_truth)
        except Exception:
            continue

        if _is_invalid_answer(given_answer):
            continue

        if given_answer == gt_core:
            llm_scores[i] = 1.0
            embed_scores[i] = 1.0
            continue

        infer_idx.append(i)
        infer_givens.append(given_answer)
        infer_gts.append(gt_core)

    if infer_idx:
        llm_parts = _llm_judge_batch(infer_givens, infer_gts)
        embed_parts = _embed_match_batch(infer_givens, infer_gts, EMBED_SIM_THRESHOLD)
        for j, i in enumerate(infer_idx):
            llm_scores[i] = llm_parts[j]
            embed_scores[i] = embed_parts[j]

    scores: list[dict[str, float]] = []
    for i in range(n):
        overall = (
            content_weight * ACCURACY_LLM_WEIGHT * llm_scores[i]
            + content_weight * ACCURACY_EMBED_WEIGHT * embed_scores[i]
            + content_weight * MODALITY_WEIGHT * modality_scores[i]
            + format_weight * format_scores[i]
        )
        scores.append({
            "overall": overall,
            "format": format_scores[i],
            "accuracy_llm": llm_scores[i],
            "accuracy_embed": embed_scores[i],
            "modality": modality_scores[i],
        })

    return scores
