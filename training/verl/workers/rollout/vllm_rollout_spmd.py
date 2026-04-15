# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import json
from contextlib import contextmanager
from dataclasses import fields
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.distributed
from tensordict import TensorDict
from transformers import PreTrainedTokenizer, ProcessorMixin
from vllm import LLM, RequestOutput, SamplingParams
from vllm.engine.arg_utils import EngineArgs

from ...protocol import DataProto
from ...tools.runner import parse_tool_calls, run_tool_call, data_url_to_image
from ...utils import torch_functional as VF
from ...utils.dataset import process_image, process_video
from ...utils.torch_dtypes import PrecisionType
from .base import BaseRollout
from .config import RolloutConfig


def _repeat_interleave(value: Union[torch.Tensor, np.ndarray], repeats: int) -> Union[torch.Tensor, np.ndarray]:
    # repeat the elements, supports both tensor and numpy array
    if isinstance(value, torch.Tensor):
        return value.repeat_interleave(repeats, dim=0)
    else:
        return np.repeat(value, repeats, axis=0)


def _get_logit_bias(processor: Optional[ProcessorMixin]) -> Optional[dict[int, float]]:
    # enforce vllm to not output image token
    # TODO: add video token
    if processor is not None and hasattr(processor, "image_token"):
        image_token_id = processor.tokenizer.convert_tokens_to_ids(processor.image_token)
        return {image_token_id: -100}
    else:
        return None


def _process_multi_modal_data(
    multi_modal_data: dict[str, Any], min_pixels: int, max_pixels: int, video_fps: float
) -> dict[str, Any]:
    # may convert image path to image object
    images, videos = [], []
    if "images" in multi_modal_data:
        for image in multi_modal_data["images"]:
            images.append(process_image(image, min_pixels, max_pixels))

    if "videos" in multi_modal_data:
        for video in multi_modal_data["videos"]:
            videos.append(process_video(video, min_pixels, max_pixels, video_fps))

    if len(images) != 0:
        return {"image": images}

    if len(videos) != 0:
        return {"video": videos}

    return None


class vLLMRollout(BaseRollout):
    def __init__(
        self,
        model_path: str,
        config: RolloutConfig,
        tokenizer: PreTrainedTokenizer,
        processor: Optional[ProcessorMixin],
    ):
        """A vLLM rollout. It requires the module is supported by the vllm.

        Args:
            module: module here follows huggingface APIs
            config: DictConfig
            tokenizer: the task/model tokenizer
        """
        super().__init__()
        self.rank = int(os.getenv("RANK", "0"))
        self.config = config
        self.tokenizer = tokenizer
        self.pad_token_id = tokenizer.pad_token_id
        self.use_tqdm = (self.rank == 0) and (not config.disable_tqdm)
        if config.tensor_parallel_size > torch.distributed.get_world_size():
            raise ValueError("Tensor parallelism size should be less than world size.")

        if config.max_num_batched_tokens < config.prompt_length + config.response_length:
            raise ValueError("max_num_batched_tokens should be greater than prompt_length + response_length.")

        engine_kwargs = {}
        if processor is not None:  # only VLMs have processor
            engine_arg_names = {f.name for f in fields(EngineArgs)}
            if "disable_mm_preprocessor_cache" in engine_arg_names:
                engine_kwargs["disable_mm_preprocessor_cache"] = True
            elif "mm_processor_cache_gb" in engine_arg_names:
                engine_kwargs["mm_processor_cache_gb"] = 0
            if config.limit_images and "limit_mm_per_prompt" in engine_arg_names:
                engine_kwargs["limit_mm_per_prompt"] = {"image": config.limit_images}

        self.inference_engine = LLM(
            model=model_path,
            skip_tokenizer_init=False,
            trust_remote_code=config.trust_remote_code,
            load_format="dummy",
            dtype=PrecisionType.to_str(PrecisionType.to_dtype(config.dtype)),
            seed=config.seed,
            max_model_len=config.max_model_len or config.prompt_length + config.response_length,
            distributed_executor_backend="external_launcher",
            tensor_parallel_size=config.tensor_parallel_size,
            gpu_memory_utilization=config.gpu_memory_utilization,
            max_num_batched_tokens=config.max_num_batched_tokens,
            disable_log_stats=config.disable_log_stats,
            enforce_eager=config.enforce_eager,
            disable_custom_all_reduce=True,
            enable_chunked_prefill=config.enable_chunked_prefill,
            enable_sleep_mode=True,
            **engine_kwargs,
        )

        # Offload vllm model to reduce peak memory usage
        self.inference_engine.sleep(level=1)

        sampling_kwargs = {
            "max_tokens": config.response_length,
            "detokenize": False,
            "logit_bias": _get_logit_bias(processor),
        }
        default_sampling_params = SamplingParams()
        for key in config.to_dict().keys():
            if hasattr(default_sampling_params, key):
                sampling_kwargs[key] = getattr(config, key)

        print(f"Sampling params: {sampling_kwargs}.")
        self.sampling_params = SamplingParams(**sampling_kwargs)

    def _build_prompt_tensors(
        self,
        raw_prompt_ids: list[list[int]],
        *,
        device: torch.device,
        prompt_length: int,
        position_channels: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        input_ids = VF.pad_2d_list_to_length(raw_prompt_ids, self.pad_token_id, max_length=prompt_length).to(device)
        attention_mask = (input_ids != self.pad_token_id).to(dtype=torch.long)
        text_pos = torch.clip(attention_mask.cumsum(dim=-1) - 1, min=0)
        if position_channels <= 1:
            position_ids = text_pos
        else:
            position_ids = text_pos.unsqueeze(1).expand(-1, position_channels, -1).contiguous()
        return input_ids, attention_mask, position_ids

    def _decode_response_texts(self, response_ids: torch.Tensor, response_mask: torch.Tensor) -> list[str]:
        lens = torch.sum(response_mask, dim=-1).tolist()
        out: list[str] = []
        for i, rlen in enumerate(lens):
            rid = response_ids[i][: int(rlen)].tolist()
            out.append(self.tokenizer.decode(rid, skip_special_tokens=True))
        return out

    def _run_tool_loop_if_enabled(
        self,
        *,
        raw_prompt_ids: list[list[int]],
        multi_modal_data: Optional[np.ndarray],
        min_pixels: int,
        max_pixels: int,
        video_fps: float,
        eos_token_id: int,
        device: torch.device,
    ) -> tuple[list[list[int]], Optional[np.ndarray], dict[str, Any]]:
        """
        Iteratively let the model emit tool calls (as JSON) and execute them.

        The continuation prompt is built purely from token ids, without touching
        the (unchanged) Jinja templates.
        """
        if not self.config.enable_tools:
            return raw_prompt_ids, multi_modal_data, {"tool_rounds": 0, "tool_calls": 0}

        tool_rounds = 0
        tool_calls_total = 0
        mm = multi_modal_data

        for _ in range(max(0, int(self.config.tool_max_rounds))):
            tool_rounds += 1

            vllm_inputs = []
            if mm is not None:
                for ids, mm_item in zip(raw_prompt_ids, mm):
                    vllm_inputs.append(
                        {
                            "prompt_token_ids": list(ids),
                            "multi_modal_data": _process_multi_modal_data(mm_item, min_pixels, max_pixels, video_fps),
                        }
                    )
            else:
                vllm_inputs = [{"prompt_token_ids": list(ids)} for ids in raw_prompt_ids]

            with self.update_sampling_params(max_tokens=int(self.config.tool_call_max_tokens), n=1, temperature=0.2):
                completions: list[RequestOutput] = self.inference_engine.generate(
                    prompts=vllm_inputs, sampling_params=self.sampling_params, use_tqdm=False
                )

            # Build a minimal response tensor to decode tool call text.
            resp_ids = [output.token_ids for completion in completions for output in completion.outputs]
            resp_ids = VF.pad_2d_list_to_length(resp_ids, self.pad_token_id, max_length=self.config.response_length).to(
                device
            )
            resp_mask = VF.get_response_mask(response_ids=resp_ids, eos_token_id=eos_token_id, dtype=torch.long)
            resp_texts = self._decode_response_texts(resp_ids, resp_mask)

            any_calls = False
            new_raw_prompt_ids: list[list[int]] = []
            new_mm_list: Optional[list[dict[str, Any]]] = [] if mm is not None else None

            for i, text in enumerate(resp_texts):
                calls = parse_tool_calls(text)
                if not calls:
                    new_raw_prompt_ids.append(raw_prompt_ids[i])
                    if new_mm_list is not None:
                        new_mm_list.append(dict(mm[i]))
                    continue

                any_calls = True
                call = calls[0]  # deterministic: execute the first call only
                tool_calls_total += 1

                # Tool context: pass the first image only (MediX-VR uses single-image prompts).
                tool_img = None
                if mm is not None and isinstance(mm[i], dict) and "images" in mm[i] and mm[i]["images"]:
                    try:
                        tool_img = process_image(mm[i]["images"][0], min_pixels, max_pixels)
                    except Exception:
                        tool_img = None

                try:
                    tool_result = run_tool_call(call, image=tool_img)
                except Exception as e:
                    tool_result = {"status": "error", "error": str(e), "content": json.dumps({"status": "error"})}

                tool_content = tool_result.get("content") or json.dumps(tool_result, ensure_ascii=False)
                tool_call_text = text.strip()

                appended_mm = dict(mm[i]) if mm is not None else {}
                appended_text = "\n" + tool_call_text + "\n"

                # If the tool returned an image, attach it as an additional <image>.
                cropped_url = tool_result.get("cropped_image_url")
                if isinstance(cropped_url, str) and cropped_url.startswith("data:image/"):
                    try:
                        crop_img = data_url_to_image(cropped_url)
                        appended_mm.setdefault("images", [])
                        appended_mm["images"] = list(appended_mm["images"]) + [crop_img]
                        appended_text += "<image>\n"
                    except Exception:
                        pass

                appended_text += f"<tool_result>{tool_content}</tool_result>\n"

                append_ids = self.tokenizer.encode(appended_text, add_special_tokens=False)
                new_raw_prompt_ids.append(list(raw_prompt_ids[i]) + list(append_ids))
                if new_mm_list is not None:
                    new_mm_list.append(appended_mm)

            raw_prompt_ids = new_raw_prompt_ids
            if new_mm_list is not None:
                mm = np.array(new_mm_list, dtype=object)

            if not any_calls:
                tool_rounds -= 1
                break

        return raw_prompt_ids, mm, {"tool_rounds": tool_rounds, "tool_calls": tool_calls_total}

    @contextmanager
    def update_sampling_params(self, **kwargs):
        # update sampling params
        old_sampling_params_args = {}
        if kwargs:
            for key, value in kwargs.items():
                if hasattr(self.sampling_params, key):
                    old_value = getattr(self.sampling_params, key)
                    try:
                        setattr(self.sampling_params, key, value)
                    except AttributeError:
                        # read-only properties (e.g. eos_token_id in vllm >= 0.18)
                        if key == "eos_token_id":
                            setattr(self.sampling_params, '_eos_token_id', value)
                    
                    old_sampling_params_args[key] = old_value

        yield
        # roll back to previous sampling params
        for key, value in old_sampling_params_args.items():
            if key == "eos_token_id":
                setattr(self.sampling_params, '_eos_token_id', value)
            else:
                setattr(self.sampling_params, key, value)

    @torch.no_grad()
    def generate_sequences(self, prompts: DataProto) -> DataProto:
        # left-padded attention_mask
        input_ids: torch.Tensor = prompts.batch["input_ids"]  # (bs, prompt_length)
        attention_mask: torch.Tensor = prompts.batch["attention_mask"]
        position_ids: torch.Tensor = prompts.batch["position_ids"]
        eos_token_id: int = prompts.meta_info["eos_token_id"]
        batch_size = input_ids.size(0)

        non_tensor_batch = prompts.non_tensor_batch
        batch_raw_prompt_ids = non_tensor_batch.pop("raw_prompt_ids")
        batch_multi_modal_data = non_tensor_batch.pop("multi_modal_data", None)
        if batch_size != len(batch_raw_prompt_ids):
            raise RuntimeError("vllm sharding manager is not work properly.")

        batch_raw_prompt_ids = [list(x) for x in batch_raw_prompt_ids]

        # Optional tool-calling loop that augments prompt ids (and multimodal data) before the final rollout.
        tool_metrics: dict[str, Any] = {"tool_rounds": 0, "tool_calls": 0}
        batch_raw_prompt_ids, batch_multi_modal_data, tool_metrics = self._run_tool_loop_if_enabled(
            raw_prompt_ids=batch_raw_prompt_ids,
            multi_modal_data=batch_multi_modal_data,
            min_pixels=prompts.meta_info["min_pixels"],
            max_pixels=prompts.meta_info["max_pixels"],
            video_fps=prompts.meta_info["video_fps"],
            eos_token_id=eos_token_id,
            device=input_ids.device,
        )

        # Rebuild padded prompt tensors from (possibly extended) raw ids.
        position_channels = position_ids.size(1) if position_ids.ndim == 3 else 1
        input_ids, attention_mask, position_ids = self._build_prompt_tensors(
            batch_raw_prompt_ids,
            device=input_ids.device,
            prompt_length=self.config.prompt_length,
            position_channels=position_channels,
        )
        batch_size = input_ids.size(0)

        if batch_multi_modal_data is not None:
            vllm_inputs = []
            for raw_prompt_ids, multi_modal_data in zip(batch_raw_prompt_ids, batch_multi_modal_data):
                vllm_inputs.append(
                    {
                        "prompt_token_ids": list(raw_prompt_ids),
                        "multi_modal_data": _process_multi_modal_data(
                            multi_modal_data,
                            prompts.meta_info["min_pixels"],
                            prompts.meta_info["max_pixels"],
                            prompts.meta_info["video_fps"],
                        ),
                    }
                )
        else:
            vllm_inputs = [{"prompt_token_ids": list(raw_prompt_ids)} for raw_prompt_ids in batch_raw_prompt_ids]

        # users can customize different sampling_params at different run
        with self.update_sampling_params(**prompts.meta_info):
            completions: list[RequestOutput] = self.inference_engine.generate(
                prompts=vllm_inputs, sampling_params=self.sampling_params, use_tqdm=self.use_tqdm
            )
            response_ids = [output.token_ids for completion in completions for output in completion.outputs]
            response_ids = VF.pad_2d_list_to_length(
                response_ids, self.pad_token_id, max_length=self.config.response_length
            ).to(input_ids.device)

            if self.sampling_params.n > 1:
                batch_size = batch_size * self.sampling_params.n
                input_ids = _repeat_interleave(input_ids, self.sampling_params.n)
                attention_mask = _repeat_interleave(attention_mask, self.sampling_params.n)
                position_ids = _repeat_interleave(position_ids, self.sampling_params.n)
                if batch_multi_modal_data is not None:
                    batch_multi_modal_data = _repeat_interleave(batch_multi_modal_data, self.sampling_params.n)

        sequence_ids = torch.cat([input_ids, response_ids], dim=-1)
        response_length = response_ids.size(1)
        delta_position_id = torch.arange(1, response_length + 1, device=position_ids.device)
        delta_position_id = delta_position_id.view(1, -1).expand(batch_size, -1)
        if position_ids.ndim == 3:  # qwen2/3(-vl) mrope: (batch_size, c, seq_length), c in {3, 4}
            delta_position_id = delta_position_id.view(batch_size, 1, -1).expand(batch_size, position_ids.size(1), -1)

        # prompt: left pad + response: right pad
        # attention_mask: [0,0,0,0,1,1,1,1 | 1,1,1,0,0,0,0,0]
        # position_ids:   [0,0,0,0,0,1,2,3 | 4,5,6,7,8,9,10,11]
        response_position_ids = position_ids[..., -1:] + delta_position_id
        position_ids = torch.cat([position_ids, response_position_ids], dim=-1)
        response_mask = VF.get_response_mask(
            response_ids=response_ids, eos_token_id=eos_token_id, dtype=attention_mask.dtype
        )
        attention_mask = torch.cat((attention_mask, response_mask), dim=-1)

        # all the tp ranks should contain the same data here. data in all ranks are valid
        batch = TensorDict(
            {
                "prompts": input_ids,
                "responses": response_ids,
                "input_ids": sequence_ids,  # here input_ids become the whole sentences
                "attention_mask": attention_mask,
                "response_mask": response_mask,
                "position_ids": position_ids,
            },
            batch_size=batch_size,
        )
        if batch_multi_modal_data is not None:
            non_tensor_batch = {"multi_modal_data": batch_multi_modal_data}
        else:
            non_tensor_batch = {}

        out = DataProto(batch=batch, non_tensor_batch=non_tensor_batch, meta_info=prompts.meta_info)
        out.non_tensor_batch["tool_rounds"] = np.array([tool_metrics.get("tool_rounds", 0)] * batch_size)
        out.non_tensor_batch["tool_calls"] = np.array([tool_metrics.get("tool_calls", 0)] * batch_size)
        return out
