import json
from datasets import load_dataset
from tqdm import tqdm
import requests
import re
from openai import OpenAI
import base64
import io
import ast
from typing import Any
from filelock import FileLock
import subprocess
import time
import psutil
import os
from PIL import Image
try:
    from tool import execute_tool, get_registered_tools
except ImportError:
    from eval.tool import execute_tool, get_registered_tools


_TOOL_CALL_BLOCK_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_TOOL_FUNCTION_RE = re.compile(
    r"<function\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*>\s*(.*?)\s*</function>",
    re.DOTALL | re.IGNORECASE,
)
_TOOL_PARAMETER_RE = re.compile(
    r"<parameter\s*=\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*>\s*(.*?)\s*</parameter>",
    re.DOTALL | re.IGNORECASE,
)


def _parse_tool_param_value(raw: str) -> Any:
    """Parse a tool parameter value emitted inside <parameter=...>...</parameter>.

    Supports JSON literals (preferred) and falls back to Python literal_eval.
    """
    s = (raw or "").strip()
    if not s:
        return ""
    # Fast-path JSON for lists/dicts/numbers/strings.
    try:
        return json.loads(s)
    except Exception:
        pass
    # Some models emit single quotes / Python-ish lists.
    try:
        return ast.literal_eval(s)
    except Exception:
        return s


def parse_tool_calls_from_text(text: str) -> list[dict[str, Any]]:
    """Extract tool calls from a model response.

    Expected format (example):
      <tool_call>
        <function=crop_image>
          <parameter=bbox>[0.2, 0.3, 0.8, 0.7]</parameter>
          <parameter=bbox_format>normalized_0_1</parameter>
        </function>
      </tool_call>

    Returns a list like:
      [{"name": "crop_image", "arguments": {"bbox": [...], "bbox_format": "normalized_0_1"}}]
    """
    if not text:
        return []

    calls: list[dict[str, Any]] = []
    for block_m in _TOOL_CALL_BLOCK_RE.finditer(text):
        block = block_m.group(1) or ""
        fn_m = _TOOL_FUNCTION_RE.search(block)
        if not fn_m:
            continue
        tool_name = (fn_m.group(1) or "").strip()
        fn_body = fn_m.group(2) or ""

        args: dict[str, Any] = {}
        for pm in _TOOL_PARAMETER_RE.finditer(fn_body):
            key = (pm.group(1) or "").strip()
            raw_val = pm.group(2) or ""
            args[key] = _parse_tool_param_value(raw_val)

        if tool_name:
            calls.append({"name": tool_name, "arguments": args})
    return calls


def execute_tool_calls_from_text(text: str, *, context: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Parse tool calls from text and execute them via eval/tool.py registry."""
    out: list[dict[str, Any]] = []
    for call in parse_tool_calls_from_text(text):
        name = call.get("name")
        args = call.get("arguments") or {}
        if not isinstance(name, str) or not name:
            continue
        if not isinstance(args, dict):
            args = {}
        try:
            result = execute_tool(name, args, context=context or {})
            out.append({"name": name, "arguments": args, "result": result})
        except Exception as e:
            out.append(
                {
                    "name": name,
                    "arguments": args,
                    "result": {
                        "status": "error",
                        "error": str(e),
                        "content": json.dumps({"status": "error", "error": str(e)}, ensure_ascii=False),
                    },
                }
            )
    return out


def load_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as file:
        for line in file:
            data.append(json.loads(line.strip()))
    return data


def load_completed_ids(file_path):
    """Return the set of sample IDs already present in a JSONL file."""
    ids = set()
    if os.path.exists(file_path):
        with open(file_path, 'r') as f:
            for line in f:
                try:
                    ids.add(json.loads(line).get("id"))
                except json.JSONDecodeError:
                    continue
    return ids


def load_dataset_with_params(params, dataset_name):
    """Load a dataset from HuggingFace and format samples for evaluation."""
    option_keys = ['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J']
    os.makedirs("./tmp", exist_ok=True)

    path = params["path"]
    name = params.get("name", "default")
    split = params.get("split", "test")

    if name == "default":
        ds = load_dataset(path, trust_remote_code=True, num_proc=8)[split]
    else:
        ds = load_dataset(path, name=name, trust_remote_code=True, num_proc=8)[split]
    ds_tmp = []
    c = 0

    for sample in tqdm(ds):
        # SLAKE: download images on first run, skip non-English samples
        if dataset_name == "slake_vqa":
            slake_dir = './tmp/slake'
            if not os.path.exists(os.path.join(slake_dir,"imgs.zip")) and not os.path.exists(os.path.join(slake_dir,"imgs")):
                os.system("wget https://huggingface.co/datasets/BoKelvin/SLAKE/resolve/main/imgs.zip")
                os.system(f"unzip imgs.zip -d {slake_dir}")
            if sample.get("q_lang") != "en":
                continue

        # MIMIC: download images from PhysioNet on first run
        if "mimic" in dataset_name:
            mimic_dir = './tmp/mimic'
            if not os.path.exists(mimic_dir):
                os.makedirs(mimic_dir)
            if os.listdir(mimic_dir) == [] or len(os.listdir(mimic_dir)) < 100:
                image_path = sample.get("image")
                cmd = f"wget -nd -r -N -c -np -P {mimic_dir} --user {os.getenv('PHYSIONET_UNAME','')} --password {os.getenv('PHYSIONET_PWD','')} {image_path}"
                print(cmd)
                os.system(cmd)
                image_path = image_path.split("/")[-1]
                image_path = os.path.join(mimic_dir, image_path)
                sample["image"] = Image.open(image_path).convert("RGB")
            else:
                image_path = sample.get("image")
                image_path = image_path.split("/")[-1]
                image_path = os.path.join(mimic_dir, image_path)
                sample["image"] = Image.open(image_path).convert("RGB")

        # Build question and answer from dataset config columns
        if isinstance(params.get('question_column'), list):
            question = ""
            for question_column in params.get('question_column'):
                question += f"{question_column.lower().capitalize()}:\n{sample.get(question_column)[0] if isinstance(sample.get(question_column),list) else sample.get(question_column)}\n\n"
            choices = params.get("choices")
            question += f"Choices:"
            for i, option in enumerate(choices):
                if option is not None:
                    question+=f"\n{option_keys[i]}. {option}"
            answer = ""
            for answer_column in params.get("answer"):
                answer += sample.get(answer_column)+"\n"
        else:
            question = f"{sample.get(params.get('question_column'))}" if sample.get(params.get('question_column')) is not None else ""
            choices = []
            if isinstance(params.get("choices_column"), list) and params.get("choices_column") != []:
                question+="\n\nChoices:"
                for choice in params.get("choices_column"):
                    choices.append(sample.get(choice))
            if isinstance(params.get("choices_column"), str):
                question+="\n\nChoices:"
                choices = sample.get(params.get("choices_column"))
                if isinstance(choices, dict):
                    choices = list(choices.values())
            for i, option in enumerate(choices):
                if option is not None:
                    question+=f"\n{option_keys[i]}. {option}"
            if 'answer_id' in params:
                answer = choices[sample.get(params.get("answer_id"))]
            if 'answer_column' in params:
                answer = sample.get(params.get("answer_column"))

        # Resolve image: SLAKE uses img_name, others use image or image_id column
        image_pil = Image.open(os.path.join(slake_dir,"imgs",sample['img_name'])).convert("RGB") if sample.get('img_name') else sample.get("image").convert("RGB") if sample.get("image") else sample.get("image_id").convert("RGB") if sample.get("image_id") else None

        # Override question for MIMIC-specific tasks
        if dataset_name == 'mimic_cxr_report_generation':
            question = """Generate a detailed report based on the scan."""
        if dataset_name == 'mimic_cxr_report_summarization':
            question = f"""Write a short summary of the following report.\n\nReport:\n{sample.get("report")}:"""
            image_pil = None

        sample_updated = {
            "id": f"{dataset_name}_{c}",
            "image": image_pil,
            "question": question.strip(),
            "answer": answer.strip(),
            "answer_idx": sample.get("answer_idx") if "answer_idx" in sample else None,
        }
        ds_tmp.append(sample_updated)
        c+=1
    return ds_tmp


def convert_to_underscored(model_name):
    """Convert 'org/model-name' to 'model_name' for use in file paths."""
    split = model_name.split('/')
    model_name = split[-2] if split[-1].strip() == "" else split[-1]
    return re.sub(r'[^a-zA-Z0-9]', '_', model_name)


def _image_to_data_url(image):
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def _assistant_message_from_completion(message):
    assistant_message = {
        "role": "assistant",
        "content": message.content or "",
    }
    tool_calls = getattr(message, "tool_calls", None) or []
    if tool_calls:
        assistant_message["tool_calls"] = [
            {
                "id": tool_call.id,
                "type": "function",
                "function": {
                    "name": tool_call.function.name,
                    "arguments": tool_call.function.arguments,
                },
            }
            for tool_call in tool_calls
        ]
    return assistant_message


def _extract_tool_calls_from_model_message(message: Any) -> list[dict[str, Any]]:
    """Extract tool calls from an OpenAI message object.

    Supports:
    - OpenAI-style structured tool calls: message.tool_calls
    - Qwen-style textual tool calls embedded in message.content:
      <tool_call><function=...>...</function></tool_call>
    """
    tool_calls = getattr(message, "tool_calls", None) or []
    out: list[dict[str, Any]] = []
    
    # openai-style tool calls
    if tool_calls:
        for tc in tool_calls:
            args_raw = getattr(tc.function, "arguments", None) or "{}"
            try:
                args = json.loads(args_raw) if isinstance(args_raw, str) else (args_raw or {})
            except Exception:
                args = {}
            out.append(
                {
                    "id": getattr(tc, "id", None) or f"local-toolcall-{len(out)}",
                    "name": tc.function.name,
                    "arguments": args if isinstance(args, dict) else {},
                }
            )
        return out

    # qwen-style textual tool calls
    content = getattr(message, "content", None) or ""
    if isinstance(content, str) and "<tool_call>" in content:
        parsed = parse_tool_calls_from_text(content)
        for i, call in enumerate(parsed):
            name = call.get("name")
            args = call.get("arguments") or {}
            if isinstance(name, str) and name:
                out.append(
                    {
                        "id": f"local-toolcall-{i}",
                        "name": name,
                        "arguments": args if isinstance(args, dict) else {},
                    }
                )
    return out


def _create_candidate_client(candidate_server="local", candidate_api_key=None):
    """Create an OpenAI-compatible client for candidate generation.
    - 'local': local vLLM on localhost:8005
    - any other string: treated as a direct base URL (e.g. http://host:port/v1)
    """
    if candidate_server == "local":
        return OpenAI(
            base_url="http://localhost:8005/v1/",
            api_key="DUMMY_KEY",
        )
    return OpenAI(
        base_url=candidate_server,
        api_key=candidate_api_key or os.getenv("OPENAI_API_KEY", "DUMMY_KEY"),
    )


def generate(sample, model_name, enable_thinking=True, use_crop_tool=False, candidate_server="local", candidate_api_key=None):
    """Generate a model response for a single sample via an OpenAI-compatible endpoint."""
    image = sample.get("image")
    question = sample.get("question")

    client = _create_candidate_client(candidate_server=candidate_server, candidate_api_key=candidate_api_key)

    messages = [{"role": "system", "content": [{"type": "text", "text": os.getenv("SYSTEM_PROMPT")}]}] if os.getenv("SYSTEM_PROMPT", None) is not None else []

    # Optionally force chain-of-thought by appending <think> token
    text = question + " <think>" if int(os.getenv("FORCE_THINK", "0")) else question

    if image is not None:
        messages.append({
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {
                        "url": _image_to_data_url(image)
                    }
                },
                {
                    "type": "text",
                    "text": (
                        text
                        + (
                            "\n\nYou may call the crop_image tool if you need a closer look at a localized image region before answering. "
                            "Use bbox [x1, y1, x2, y2] and prefer normalized_0_1 coordinates."
                            if use_crop_tool
                            else ""
                        )
                    ),
                },
            ]
        })
    else:
        messages.append({
            "role": "user",
            "content": [{"type": "text", "text": text}]
        })

    req = dict(
        model=model_name,
        messages=messages,
        max_tokens=2048,
        temperature=0.0,
        top_p=1.0,
        timeout=180,
    )
    if not enable_thinking:
        req["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    if use_crop_tool and image is not None:
        req["tools"] = get_registered_tools()
        req["tool_choice"] = "auto"
        req["parallel_tool_calls"] = False

    
    completion = client.chat.completions.create(**req)
    message = completion.choices[0].message

    if not (use_crop_tool and image is not None):
        return message.content, messages

    max_tool_rounds = 3
    for _ in range(max_tool_rounds):
        if completion.choices[0].finish_reason=="stop":
            break
        extracted_calls = _extract_tool_calls_from_model_message(message)

        messages.append(_assistant_message_from_completion(message))

        for tool_call in extracted_calls:
            try:
                tool_name = tool_call["name"]
                args = tool_call.get("arguments") or {}
                if not isinstance(args, dict):
                    args = {}
                tool_result = execute_tool(tool_name, args, context={"image": image})
            except Exception as e:
                tool_result = {
                    "content": json.dumps(
                        {
                            "status": "error",
                            "error": str(e),
                        },
                        ensure_ascii=False,
                    )
                }

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call["id"],
                "content": tool_result["content"],
            })

        completion = client.chat.completions.create(**req)
        message = completion.choices[0].message

    return message.content, messages


def _create_eval_client(judge_server='local'):
    """Create an OpenAI-compatible client for the eval judge model.
    - 'local': local vLLM on localhost:8005
    - 'openrouter': OpenRouter (reads OPENROUTER_BASE_URL / OPENROUTER_API_KEY from env)
    - any other string: treated as a direct base URL (e.g. http://host:port/v1)
    """
    if judge_server == 'local':
        return OpenAI(
            base_url="http://localhost:8005/v1/",
            api_key="DUMMY_KEY",
        )
    elif judge_server == 'openrouter':
        return OpenAI(
            base_url=os.getenv('OPENROUTER_BASE_URL'),
            api_key=os.getenv('OPENROUTER_API_KEY', 'DUMMY_KEY'),
        )
    else:
        return OpenAI(
            base_url=judge_server,
            api_key=os.getenv('OPENAI_API_KEY', 'DUMMY_KEY'),
        )
        


def _eval_completion(client, model_name, messages):
    """Request a completion from the eval judge model."""
    response = client.chat.completions.create(
        model=model_name,
        messages=messages,
        temperature=0.0,
        max_tokens=10096,
        top_p=1.0,
        timeout=180
    )
    msg = response.choices[0].message
    content = msg.content or ""
    return content


def _run_eval_rounds(client, model_name, messages, num_rounds=3):
    """Run multiple evaluation rounds, asking the judge to reevaluate each time.
    Returns list of scores from each round.
    """
    scores = []
    for i in range(num_rounds):
        out = _eval_completion(client, model_name, messages)
        if out:
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": out}]
            })
            messages.append({
                "role": "user",
                "content": [{"type": "text", "text": "Please reevaluate and make sure your judgment is correct."}]
            })
            if '</think>' in out:
                out = out.split('</think>')[-1].strip()
            elif '</thinking>' in out:
                out = out.split('</thinking>')[-1].strip()
            start = out.find("{")
            end = out.rfind("}") + 1
            out = out[start:end]
            out = json.loads(out)
            scores.append(int(out['score']))
        else:
            pass
    return scores, out


def evaluate(sample, model_name="Qwen/Qwen3-14B", judge_server='local'):
    """Score a predicted answer against the ground truth using an LLM judge.
    MIMIC tasks use averaged 0-5 scores; all others use majority-vote binary scoring.
    """
    question = sample["question"]
    correct_answer = sample["answer"]
    predicted_answer = sample["response"]

    if '</think>' in predicted_answer:
        predicted_answer = predicted_answer.split('</think>')[-1].strip()
    elif '</thinking>' in predicted_answer:
        predicted_answer = predicted_answer.split('</thinking>')[-1].strip()

    client = _create_eval_client(judge_server)

    no_think_suffix = " /no_think"

    BASE_PROMPT = f"""You are a medical expert.

Your task is to evaluate whether the Predicted Answer correctly answers the Medical Question, based on the Ground Truth (Correct Answer) provided.

Question:
{question}

Correct Answer:
{correct_answer}

Predicted Answer:
{predicted_answer}

Score 1 if the predicted answer matches the correct answer either fully in text or by indicating the correct option label (e.g., "B", "Option B", or a paraphrased version that clearly identifies the correct choice). Score 0 if the predicted answer is incorrect or points to the wrong option.

Respond strictly in the following JSON format:

```json
{{
"score": <score>
}}
```{no_think_suffix}"""

    MIMIC_PROMPT = f"""You are a medical expert evaluating the clinical accuracy, completeness, and relevance of a generated medical report or summary.

Your task is to compare an AI-generated report or summary to a reference (gold standard) report or summary, based on a clinical instruction or question. Assess the generated output on how well it preserves key clinical information, factual correctness, and clinical reasoning relevant to the task.

Assign a score between 0 and 5 using the following scale:

0 - Completely incorrect: Clinically irrelevant, misleading, or factually wrong. No meaningful alignment with the instruction or reference.

1 - Poor match: Barely relevant or mostly incorrect. Contains significant clinical misinformation or omits nearly all critical details.

2 - Weak match: Some fragments of relevant content are present, but major clinical errors or omissions exist. Clinical utility is low.

3 - Fair match: Contains several relevant points, but includes notable errors, missing findings, or misinterpretations that affect clinical reliability.

4 - Good match: Mostly accurate and clinically sound. Minor issues or missing details, but the overall meaning and purpose are preserved.

5 - Perfect or near-perfect match: Clinically accurate, complete, and faithful to the instruction and reference. No significant omissions or errors.

Respond only in the following example JSON format:

Example JSON format:
```json
{{
"score": <score between 0 and 5>
}}
```

Now, evaluate the following:

### Clinical Instruction or Question::
{question}

### Reference Report or Summary:
{correct_answer}

### AI-Generated Report or Summary:
{predicted_answer}{no_think_suffix}"""

    PROMPT = MIMIC_PROMPT if 'mimic' in sample["id"] else BASE_PROMPT
    messages = [
        {"role": "user", "content": [{"type": "text", "text": PROMPT}]}
    ]

    scores, out = _run_eval_rounds(client, model_name, messages)

    # MIMIC: average the 0-5 scores; others: majority vote on binary 0/1
    if 'mimic' in sample["id"]:
        out['score'] = sum(scores) / len(scores)
    else:
        # majority vote on binary 0/1 scores
        if len(scores) ==3:
            out['score'] = 1 if scores.count(1) >= 2 else 0
        elif len(scores) == 0:
            out['score'] = 0
        else:
            out['score'] = min(scores)

    return out


def process_sample(sample, output_file, model_name, enable_thinking=True, use_crop_tool=False, candidate_server="local", candidate_api_key=None):
    """Generate a response for a sample and append to the output JSONL file."""
    try:
        response, messages = generate(
            sample,
            model_name,
            enable_thinking=enable_thinking,
            use_crop_tool=use_crop_tool,
            candidate_server=candidate_server,
            candidate_api_key=candidate_api_key,
        )
        # extract tool calls from messages
        tool_calls = []
        for message in messages:
            remove_image_url(message)
            if message['role'] == 'tool':
                tool_calls.append(message['content'])
    except Exception as e:
        # Must not raise in multiprocessing workers (some exception types are not picklable).
        print(f"Generation error: {e}")
        raise Exception(f"Generation error: {e}")
    result = {
        "id": sample["id"],
        "question": sample["question"],
        "answer": sample["answer"],
        "response": response,
        "answer_idx": sample.get("answer_idx"),
        "tool_calls": tool_calls,
    }
    
            

    lock_file = f"{output_file}.lock"
    with FileLock(lock_file):
        with open(output_file, 'a') as f:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    return result

def remove_image_url(obj_d):
        if isinstance(obj_d, dict):
            if "type" in obj_d and obj_d["type"] == "image_url":
                obj_d["image_url"] = "hidden"
            else:
                for k, v in obj_d.items():
                    obj_d[k] = remove_image_url(v)
        elif isinstance(obj_d, list):
            [remove_image_url(v) for v in obj_d]
            
        return obj_d
    
def process_evaluation(sample, eval_file, model_name, judge_server='local'):
    """Evaluate a sample's response and append to the eval JSONL file."""
    try:
        evaluation_result = evaluate(sample, model_name, judge_server)
    except Exception as e:
        # Must not raise in multiprocessing workers (some exception types are not picklable).
        evaluation_result = {"score": 0, "error": f"{type(e).__name__}: {e}"}

    sample['answer_idx'] = sample.get("answer_idx")
    sample['evaluation'] = evaluation_result
    result = sample

    lock_file = f"{eval_file}.lock"
    with FileLock(lock_file):
        with open(eval_file, 'a') as f:
            f.write(json.dumps(result, ensure_ascii=False) + '\n')

    return result


def _tiktoken_encodings_base_for_vllm():
    """Local tiktoken files for gpt-oss / openai_harmony if Azure CDN is blocked on compute."""
    if os.environ.get("TIKTOKEN_ENCODINGS_BASE"):
        return os.environ["TIKTOKEN_ENCODINGS_BASE"]
    user = os.environ.get("USER", "")
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    candidates = []
    scratch = os.environ.get("SCRATCH")
    if scratch:
        candidates.append(os.path.join(scratch, "MediX-R1", "tiktoken_encodings"))
    if user:
        candidates.append(os.path.join("/scratch/u6gd", user, "MediX-R1", "tiktoken_encodings"))
    candidates.append(os.path.join(repo_root, "tiktoken_encodings"))
    for cand in candidates:
        if os.path.isfile(os.path.join(cand, "o200k_base.tiktoken")) and os.path.isfile(
            os.path.join(cand, "cl100k_base.tiktoken")
        ):
            return cand
    return None


def start_vllm_server(model_name, tensor_parallel_size):
    """Start a vLLM server as a background process and block until it's ready."""
    vllm_bin = os.environ.get(
        "VLLM_BIN",
        "/lus/lfs1aip2/projects/u6gd/runtime/miniforge3/envs/medix-r1/bin/vllm",
    )
    cmd = [
        vllm_bin, "serve", model_name,
        "--tensor-parallel-size", tensor_parallel_size,
        "--max-model-len", "10000",
        "--max-num-seqs", "256",
        "--port", "8005",
        "--trust-remote-code",
        "--gpu-memory-utilization", "0.9",
        "--enable-chunked-prefill",
        "--enable-auto-tool-choice",
    ]
    if 'Qwen' in model_name:
        cmd.append("--tool-call-parser=qwen3_coder")

    print(f"Starting VLLM server with model {model_name}...")

    os.makedirs("./logs", exist_ok=True)
    log_file_path = "./logs/vllm_logs.txt"
    print(f"Check {log_file_path} for vLLM logs...")
    log_file = open(log_file_path, "w")

    run_env = os.environ.copy()
    ti = _tiktoken_encodings_base_for_vllm()
    if ti:
        run_env["TIKTOKEN_ENCODINGS_BASE"] = ti

    server_process = subprocess.Popen(
        cmd,
        stdout=log_file,
        stderr=log_file,
        env=run_env,
    )

    url = "http://localhost:8005/v1/models"
    print("Waiting for VLLM server to become available...")

    while True:
        try:
            response = requests.get(url, timeout=5)
            response.raise_for_status()
            print("\nServer is up and model is ready.")
            break
        except (requests.exceptions.ConnectionError, requests.exceptions.Timeout):
            print(".", end="", flush=True)
            time.sleep(5)
        except requests.exceptions.RequestException as e:
            print(f"\nUnexpected error: {e}")
            break

    return server_process


def kill_server_process(process):
    """Kill the vLLM server process and all its children."""
    if process:
        print("Shutting down VLLM server...")
        try:
            parent = psutil.Process(process.pid)
            for child in parent.children(recursive=True):
                child.terminate()
            parent.terminate()

            gone, still_alive = psutil.wait_procs([parent], timeout=10)
            for p in still_alive:
                p.kill()

            print("VLLM server process terminated successfully")
        except Exception as e:
            print(f"Error killing VLLM server: {e}")
            process.kill()
