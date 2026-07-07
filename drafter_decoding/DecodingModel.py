import csv
import json
import os
import time
from typing import Dict, Optional, Tuple

import torch.nn as nn
import torch

from .CacherManager import CacheManager
from .Config import Config
from .KVCacheModel import KVCacheModel
from .TreeCache import TreeCache
from .modeling_llama_kv import LlamaForCausalLM as KVLlamaForCausalLM
from .modeling_qwen2_kv import Qwen2ForCausalLM as KVQwen2ForCausalLM
from drafter_decoding.kv_cache import initialize_past_key_values
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
import torch.distributed as dist

from .modeling_qwen3_kv import Qwen3ForCausalLM
from .util import seed_everything, InferenceData


def color_print(content: str, color_number: int = 4):
    """print content with color. Some color numbers are listed: Gray: 0, Red: 1, Green: 2, Yellow: 3, Blue: 4."""
    # if self.accelerator.is_main_process:
    print(f"\033[9{color_number}m{content}\033[0m")


class DecodingModel(nn.Module):
    def __init__(self,
                 model,
                 model_name_or_path,
                 device: torch.device,
                 parser_args = None,
                 *args, **kwargs):
        super().__init__(*args, **kwargs)
        if parser_args is not None:
            seed_everything(parser_args.seed)
            self.parser_args = parser_args
            self.seed = parser_args.seed

            # 从 args 中获取分布式参数
            self.rank = parser_args.rank  # 当前进程的全局排名
            self.world_size = parser_args.world_size  # 总进程数
            self.local_rank = parser_args.local_rank  # 本地设备上的排名（如单机多卡时为 GPU ID）

            self.is_drafter: bool = False
            self.is_target_model = False
            self.cuda_device_count: int = torch.cuda.device_count()
            dist.init_process_group(
                backend='nccl',  # 如果是纯 CPU 用 'gloo'，GPU 建议 'nccl'
                init_method='tcp://127.0.0.1:12345',  # 或者从 args 传入
                rank=self.rank,
                world_size=self.world_size
            )
            self.eval_mode = parser_args.eval_mode
            self.is_llama: bool = False
            self.is_qwen: bool = False
            print(f"执行到这里{self.parser_args.target_model_dir.lower()}")
            if 'llama' in self.parser_args.target_model_dir.lower(): # default is llama
                self.is_llama = True
            if 'qwen' in self.parser_args.target_model_dir.lower():
                self.is_qwen = True
            if parser_args.eval_mode == "two_model":
                self._init_two_model_config()
            elif parser_args.eval_mode == "three_model":
                pass
            elif parser_args.eval_mode in ("single_model", "speculative"):
                self._init_single_model_config()
            # load_model
            self.assistant_model = None
            self._load_model()
            # self.inference_data = InferenceData(self.rank)
            self.hidden_size = self.model.lm_head.weight.shape[-1]
            self.vocab_size = self.model.lm_head.weight.shape[0]
            self.tokenizer = AutoTokenizer.from_pretrained(self.parser_args.target_model_dir)
            self.model_name = parser_args.model_name
            self.max_tokens = parser_args.max_tokens
            self.temperature = parser_args.temperature
            self.top_k = parser_args.top_k
            self.top_p = parser_args.top_p
            self.enable_thinking = parser_args.enable_thinking
            self.branch_prediction_num = parser_args.branch_prediction_num
            self.drafters_num = len(parser_args.draft_models_dir)
            self.target_model_rank_num = self.drafters_num
            self.dataset_name = ""
            self.verified_len: int = 0
            self.inference_data = InferenceData(self.rank)
            self.drafter_forward_time: int = 0
            self.communication_ratio: int = parser_args.communication_ratio
            self.sum = 0
            dist.barrier()
            return
        self.model = model
        self.hidden_size = model.lm_head.weight.shape[-1]
        self.vocab_size = model.lm_head.weight.shape[0]
        self.model_name_or_path = model_name_or_path
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
        self.verified_len: int = 0
        self.temperature = 0.0
        self.top_k = 0
        self.top_p = 1.0
        self.enable_thinking = True
        self.assistant_model = None

    def _init_two_model_config(self) -> None:
        color_print(f"初始化", self.rank)
        if self.local_rank == 0 and torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
            self.is_drafter = True
        elif self.local_rank == 1 and torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f"cuda:{self.local_rank}")
            self.is_target_model = True
            self.combination_buffer = torch.zeros(self.parser_args.max_depth, self.parser_args.nodes_per_layer * 4 + 1, device=self.device)

    def _init_single_model_config(self) -> None:
        color_print(f" single model running...")
        self.is_target_model = True
        self.device = torch.device(f"cuda:0")

    def _load_model(self):
        torch.set_grad_enabled(False)
        if self.eval_mode == "two_model":
            print(f"进程 {self.local_rank} 的本地设备: {self.device}")
            # 所有模型仅用于推理，禁用梯度
            if self.is_drafter:
                color_print(f"{self.device} Loading models:{self.parser_args.draft_models_dir[self.local_rank]}\n",
                                 self.rank)
                # Draft 模型：严格绑定到当前设备
                # caution drafter should use KVLlamaForCausalLM as the model
                if self.is_llama:
                    self.model = KVLlamaForCausalLM.from_pretrained(
                        self.parser_args.draft_models_dir[self.local_rank],
                        device_map={"": self.device},  # 显式指定GPU索引
                        torch_dtype=torch.bfloat16,
                        trust_remote_code=True
                    ).eval()
                if self.is_qwen:
                    self.model = Qwen3ForCausalLM.from_pretrained(
                        self.parser_args.draft_models_dir[self.local_rank],
                        device_map={"": self.device},  # 显式指定GPU索引
                        torch_dtype=torch.bfloat16,
                        trust_remote_code=True
                    )
            if self.is_target_model:
                config = AutoConfig.from_pretrained(self.parser_args.target_model_dir)
                device_map = {"": self.device}
                if self.cuda_device_count == 3:
                    num_layers = config.num_hidden_layers
                    split_point = num_layers // 2 + 1
                    device_map = {
                        "model.embed_tokens": "cuda:1",
                        **{f"model.layers.{i}": "cuda:1" for i in range(0, split_point)},
                        **{f"model.layers.{i}": "cuda:2" for i in range(split_point, num_layers)},
                        "model.norm": "cuda:2",
                        "model.rotary_emb": "cuda:2",
                        "lm_head": "cuda:2",
                    }
                print(device_map)
                color_print(f"Loading models:{self.parser_args.target_model_dir}\n", self.rank)
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.parser_args.target_model_dir,
                    device_map=device_map,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                ).eval()
                # print(self.model)
        if self.eval_mode == "speculative":
            if len(self.parser_args.draft_models_dir) == 0:
                raise ValueError(
                    "speculative mode requires at least one draft model in `--draft_models`."
                )

            color_print(f"loading target model from {self.parser_args.target_model_dir}")
            device_map = {"": self.device}
            if "70" in self.parser_args.target_model_dir:
                config = AutoConfig.from_pretrained(self.parser_args.target_model_dir)
                num_layers = config.num_hidden_layers
                split_point = num_layers // 2 + 1
                device_map = {
                    "model.embed_tokens": "cuda:0",
                    **{f"model.layers.{i}": "cuda:0" for i in range(0, split_point)},
                    **{f"model.layers.{i}": "cuda:1" for i in range(split_point, num_layers)},
                    "model.norm": "cuda:1",
                    "model.rotary_emb": "cuda:1",
                    "lm_head": "cuda:1",
                }
            self.model = AutoModelForCausalLM.from_pretrained(
                self.parser_args.target_model_dir,
                device_map=device_map,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            ).eval()

            assistant_model_dir = self.parser_args.draft_models_dir[0]
            color_print(f"loading assistant model from {assistant_model_dir}")
            self.assistant_model = AutoModelForCausalLM.from_pretrained(
                assistant_model_dir,
                device_map={"": self.device},
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            ).eval()

        if self.eval_mode == "single_model":
            color_print(f"loading model from {self.parser_args.target_model_dir}")
            device_map = {"": self.device}
            if "70" in self.parser_args.target_model_dir:
                print("self.parser_args.target_model_dir")
                config = AutoConfig.from_pretrained(self.parser_args.target_model_dir)
                num_layers = config.num_hidden_layers
                split_point = num_layers // 2 + 1
                device_map = {
                    "model.embed_tokens": "cuda:0",
                    **{f"model.layers.{i}": "cuda:0" for i in range(0, split_point)},
                    **{f"model.layers.{i}": "cuda:1" for i in range(split_point, num_layers)},
                    "model.norm": "cuda:1",
                    "model.rotary_emb": "cuda:1",
                    "lm_head": "cuda:1",
                }
            if self.is_qwen:
                # Qwen single-model baseline uses native HF model/cache semantics.
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.parser_args.target_model_dir,
                    device_map=device_map,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                ).eval()
            elif self.is_llama:
                self.model = KVLlamaForCausalLM.from_pretrained(
                    self.parser_args.target_model_dir,
                    device_map=device_map,
                    torch_dtype=torch.bfloat16,
                    trust_remote_code=True,
                ).eval()

    def get_tokenizer(self):
        return self.tokenizer

    def run_two_model_decode(self,
                             input_ids: torch.Tensor,
                             nodes_per_layer: int,
                             max_depth: int):
        use_profile_chain = bool(getattr(self.parser_args, "profile_system_overhead", False))
        if use_profile_chain:
            if self.is_target_model:
                return self.decoding_with_cache_sycn_profile_overhead(input_ids, nodes_per_layer, max_depth)
            if self.is_drafter:
                self.draft_profile_overhead(input_ids, nodes_per_layer, max_depth)
                return None
            return None

        if self.is_target_model:
            return self.decoding_with_cache_sycn(input_ids, nodes_per_layer, max_depth)
        if self.is_drafter:
            self.draft(input_ids, nodes_per_layer, max_depth)
            return None
        return None

    @staticmethod
    def _new_overhead_stats(role: str,
                            rank: int,
                            communication_ratio: int,
                            nodes_per_layer: int,
                            max_depth: int) -> Dict[str, float]:
        return {
            "role": role,
            "rank": float(rank),
            "communication_ratio": float(communication_ratio),
            "nodes_per_layer": float(nodes_per_layer),
            "max_depth": float(max_depth),
            "cycles": 0.0,
            "model_time": 0.0,
            "tree_time": 0.0,
            "comm_time": 0.0,
            "wait_time": 0.0,
            "misc_time": 0.0,
            "other_time": 0.0,
            "wall_time": 0.0,
            "timestamp": time.time(),
        }

    @staticmethod
    def _safe_pct(value: float, total: float) -> float:
        if total <= 0:
            return 0.0
        return value * 100.0 / total

    def _profile_clock_start(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    def _profile_clock_end(self, start_time: float) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.perf_counter() - start_time

    @staticmethod
    def _profile_sync_target(peer_rank: int,
                             ready_buf: torch.Tensor,
                             ack_buf: torch.Tensor,
                             step_id: int) -> float:
        ready_buf[0] = step_id
        if ready_buf.is_cuda:
            torch.cuda.synchronize(ready_buf.device)
        wait_start = time.perf_counter()
        dist.send(ready_buf, dst=peer_rank)
        dist.recv(ack_buf, src=peer_rank)
        if ready_buf.is_cuda:
            torch.cuda.synchronize(ready_buf.device)
        return time.perf_counter() - wait_start

    @staticmethod
    def _profile_sync_drafter(peer_rank: int,
                              ready_buf: torch.Tensor,
                              ack_buf: torch.Tensor) -> float:
        if ready_buf.is_cuda:
            torch.cuda.synchronize(ready_buf.device)
        wait_start = time.perf_counter()
        dist.recv(ready_buf, src=peer_rank)
        ack_buf[0] = ready_buf[0]
        dist.send(ack_buf, dst=peer_rank)
        if ready_buf.is_cuda:
            torch.cuda.synchronize(ready_buf.device)
        return time.perf_counter() - wait_start

    def _flush_overhead_stats(self, stats: Dict[str, float]) -> None:
        wall_time = stats["wall_time"]
        for key in ("model_time", "tree_time", "comm_time", "wait_time", "misc_time", "other_time"):
            stats[f"{key}_pct"] = self._safe_pct(stats[key], wall_time)
        stats["idle_proxy_time"] = stats["wait_time"] + stats["misc_time"] + stats["other_time"]
        stats["idle_proxy_time_pct"] = self._safe_pct(stats["idle_proxy_time"], wall_time)

        out_dir = getattr(self.parser_args, "exp_name", os.getcwd())
        os.makedirs(out_dir, exist_ok=True)
        role = str(stats["role"])
        rank = int(stats["rank"])
        json_path = os.path.join(out_dir, f"system_overhead_{role}_rank{rank}.jsonl")
        csv_path = os.path.join(out_dir, f"system_overhead_{role}_rank{rank}.csv")

        with open(json_path, "a", encoding="utf-8") as jf:
            jf.write(json.dumps(stats, ensure_ascii=False) + "\n")

        fieldnames = [
            "timestamp",
            "role",
            "rank",
            "communication_ratio",
            "nodes_per_layer",
            "max_depth",
            "cycles",
            "wall_time",
            "model_time",
            "tree_time",
            "comm_time",
            "wait_time",
            "misc_time",
            "other_time",
            "idle_proxy_time",
            "model_time_pct",
            "tree_time_pct",
            "comm_time_pct",
            "wait_time_pct",
            "misc_time_pct",
            "other_time_pct",
            "idle_proxy_time_pct",
        ]
        write_header = (not os.path.exists(csv_path)) or os.path.getsize(csv_path) == 0
        with open(csv_path, "a", newline="", encoding="utf-8") as cf:
            writer = csv.DictWriter(cf, fieldnames=fieldnames)
            if write_header:
                writer.writeheader()
            writer.writerow({
                "timestamp": stats["timestamp"],
                "role": stats["role"],
                "rank": int(stats["rank"]),
                "communication_ratio": int(stats["communication_ratio"]),
                "nodes_per_layer": int(stats["nodes_per_layer"]),
                "max_depth": int(stats["max_depth"]),
                "cycles": int(stats["cycles"]),
                "wall_time": stats["wall_time"],
                "model_time": stats["model_time"],
                "tree_time": stats["tree_time"],
                "comm_time": stats["comm_time"],
                "wait_time": stats["wait_time"],
                "misc_time": stats["misc_time"],
                "other_time": stats["other_time"],
                "idle_proxy_time": stats["idle_proxy_time"],
                "model_time_pct": stats["model_time_pct"],
                "tree_time_pct": stats["tree_time_pct"],
                "comm_time_pct": stats["comm_time_pct"],
                "wait_time_pct": stats["wait_time_pct"],
                "misc_time_pct": stats["misc_time_pct"],
                "other_time_pct": stats["other_time_pct"],
                "idle_proxy_time_pct": stats["idle_proxy_time_pct"],
            })

        self.color_print(
            (
                f"[PROFILE][{role}] wall={stats['wall_time']:.6f}s | "
                f"model={stats['model_time']:.6f}s({stats['model_time_pct']:.2f}%) | "
                f"tree={stats['tree_time']:.6f}s({stats['tree_time_pct']:.2f}%) | "
                f"comm={stats['comm_time']:.6f}s({stats['comm_time_pct']:.2f}%) | "
                f"wait={stats['wait_time']:.6f}s({stats['wait_time_pct']:.2f}%) | "
                f"misc={stats['misc_time']:.6f}s({stats['misc_time_pct']:.2f}%) | "
                f"other={stats['other_time']:.6f}s({stats['other_time_pct']:.2f}%) | "
                f"idle~={stats['idle_proxy_time']:.6f}s({stats['idle_proxy_time_pct']:.2f}%) | "
                f"cycles={int(stats['cycles'])}"
            ),
            3,
        )

    @classmethod
    def from_pretrained(
            cls,
            main_device: str,
            draft_model_path=None,
            target_model_path=None,
            **kwargs,
    ):
        model_name = 'llama'
        # drafter using the customized model
        if draft_model_path is not None:
            model_path = draft_model_path
            if 'llama' in draft_model_path.lower():
                print(f" load llama model from {draft_model_path}")
                model = KVLlamaForCausalLM.from_pretrained(
                    draft_model_path, **kwargs
                ).eval()
            if 'qwen' in draft_model_path.lower():
                model_name = 'qwen'
                print(f" load qwen model from {draft_model_path}")
                model = KVQwen2ForCausalLM.from_pretrained(
                    draft_model_path, **kwargs
                ).eval()

        # target model using the class from transformers lib on huggingface
        elif target_model_path is not None:
            model_path = target_model_path
            model = AutoModelForCausalLM.from_pretrained(target_model_path,
                                                         **kwargs).eval()
        # cls() 调用 MyClass 的 __init__ 方法创建了一个新实例
        ret = cls(model, model_path, device=main_device)
        ret.model_name = model_name
        return ret

    def color_print(self, content: str, color_number: int = 4):
        """print content with color. Some color numbers are listed: Gray: 0, Red: 1, Green: 2, Yellow: 3, Blue: 4."""
        # if self.accelerator.is_main_process:
        print(f"\033[9{color_number}m{content}\033[0m")

    def _compact_inference_metrics(self, inference_view: Optional[Dict]) -> Dict:
        if not inference_view:
            return {}
        fields = ("mean_acc_len", "forward_time", "reject_len_list", "acc_len_list")
        return {field: inference_view.get(field) for field in fields if field in inference_view}

    def process_tree_mask(self, tree_attention_mask, init_len):
        # todo 考虑封装到 Tree 中
        rows, tree_cols = tree_attention_mask.shape
        # Qwen path benefits from lower-bandwidth mask dtype; keep Llama path in float32.
        if self.is_qwen:
            mask_dtype = self.model.dtype
        if self.is_llama:
            mask_dtype = torch.float32

        min_value = torch.finfo(mask_dtype).min
        attention_mask = torch.zeros(
            (rows, init_len + tree_cols),
            device=tree_attention_mask.device,
            dtype=mask_dtype,
        )

        # tree_attention_mask uses 1 as keep, 0 as masked.
        tree_keep = tree_attention_mask.to(dtype=torch.bool)
        attention_mask[:, init_len:] = (~tree_keep).to(mask_dtype) * min_value
        return attention_mask.unsqueeze(0).unsqueeze(0)

    def _use_sampling(self) -> bool:
        return bool(
            self.temperature > 1e-5
            or self.top_k > 0
            or (0.0 < self.top_p < 1.0)
        )

    def _select_next_token(self, logits: torch.Tensor) -> torch.Tensor:
        next_token_logits = logits[:, -1, :]
        if not self._use_sampling():
            return torch.argmax(next_token_logits, dim=-1, keepdim=True)

        if self.temperature > 1e-5 and self.temperature != 1.0:
            next_token_logits = next_token_logits / self.temperature

        if self.top_k > 0:
            top_k = min(self.top_k, next_token_logits.size(-1))
            kth = torch.topk(next_token_logits, top_k, dim=-1).values[..., -1, None]
            next_token_logits = torch.where(
                next_token_logits < kth,
                torch.full_like(next_token_logits, float("-inf")),
                next_token_logits,
            )

        if 0.0 < self.top_p < 1.0:
            sorted_logits, sorted_indices = torch.sort(next_token_logits, descending=True, dim=-1)
            sorted_probs = torch.softmax(sorted_logits, dim=-1)
            cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
            sorted_indices_to_remove = cumulative_probs > self.top_p
            sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
            sorted_indices_to_remove[..., 0] = False
            indices_to_remove = torch.zeros_like(next_token_logits, dtype=torch.bool)
            indices_to_remove.scatter_(dim=-1, index=sorted_indices, src=sorted_indices_to_remove)
            next_token_logits = next_token_logits.masked_fill(indices_to_remove, float("-inf"))

        probs = torch.softmax(next_token_logits, dim=-1)
        probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        probs_sum = probs.sum(dim=-1, keepdim=True)
        if torch.any(probs_sum.squeeze(-1) <= 0):
            return torch.argmax(next_token_logits, dim=-1, keepdim=True)
        probs = probs / probs_sum
        return torch.multinomial(probs, num_samples=1)

    @staticmethod
    def _extract_logits_and_past(outputs):
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        past_key_values = (
            outputs.past_key_values
            if hasattr(outputs, "past_key_values")
            else (outputs[1] if len(outputs) > 1 else None)
        )
        return logits, past_key_values

    @staticmethod
    def _truncate_past_key_values_generic(past_key_values, end_pos: int):
        if past_key_values is None:
            return None

        crop_fn = getattr(past_key_values, "crop", None)
        if callable(crop_fn):
            crop_fn(end_pos)
            return past_key_values

        truncate_fn = getattr(past_key_values, "truncate", None)
        if callable(truncate_fn):
            truncate_fn(end_pos)
            return past_key_values

        key_cache = getattr(past_key_values, "key_cache", None)
        value_cache = getattr(past_key_values, "value_cache", None)
        if key_cache is not None and value_cache is not None:
            for i in range(len(key_cache)):
                key_cache[i] = key_cache[i][..., :end_pos, :]
                value_cache[i] = value_cache[i][..., :end_pos, :]
            return past_key_values

        if isinstance(past_key_values, (list, tuple)):
            truncated = [(k[..., :end_pos, :], v[..., :end_pos, :]) for k, v in past_key_values]
            if isinstance(past_key_values, tuple):
                return tuple(truncated)
            return truncated

        raise TypeError(
            f"Unsupported `past_key_values` type: {type(past_key_values)}. "
            "Expected a Transformers Cache object or legacy (k, v) tuples."
        )

    def _spec_prefill_with_cache(self, model: nn.Module, input_ids: torch.Tensor):
        attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        logits, past_key_values = self._extract_logits_and_past(outputs)
        if past_key_values is None:
            raise RuntimeError("Speculative path expected `past_key_values`, but got None.")
        return past_key_values, logits[:, -1:, :]

    def _spec_step_with_cache(self,
                              model: nn.Module,
                              token: torch.Tensor,
                              past_key_values,
                              cache_len: int):
        attention_mask = torch.ones(
            (token.shape[0], cache_len + token.shape[1]),
            dtype=torch.long,
            device=token.device,
        )
        outputs = model(
            input_ids=token,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
        )
        logits, next_past = self._extract_logits_and_past(outputs)
        if next_past is None:
            raise RuntimeError("Speculative path expected `past_key_values`, but got None.")
        return next_past, logits[:, -1:, :], cache_len + token.shape[1]

    @torch.no_grad()
    def autoregressive_decoding_native(self,
                              input_ids: torch.Tensor,
                                       max_tokens:int = 512) -> torch.Tensor:
        assert input_ids.shape[0] == 1, "Only support batch size 1 for now!!"
        # 将输入移动到与模型相同的设备
        input_ids = input_ids.to(self.device)

        # 避免修改原始 input_ids
        prompt_input_ids = input_ids.clone()
        original_input_length = prompt_input_ids.shape[1]

        # 设置生成参数
        temperature = 1.0  # 控制随机性 (越低越确定)

        # --- KV Cache 修改开始 ---
        output_ids = prompt_input_ids  # output_ids 将包含提示和生成的部分
        past_key_values = None  # 初始化 past_key_values

        if not hasattr(self,"max_tokens"):
            self.max_tokens = max_tokens
        for i in range(self.max_tokens):
            with torch.no_grad():  # 推理时不需要计算梯度
                # 如果有 past_key_values，我们只需要将最后一个 token 作为输入
                if past_key_values is not None:
                    # 对于后续的 token，输入应该是最后一个生成的 token
                    current_input_ids = output_ids[:, -1:]  # 形状: (batch_size, 1)
                else:
                    # 第一次迭代，输入是完整的提示
                    current_input_ids = prompt_input_ids

                # 模型调用，传入 past_key_values 并请求返回它们
                # use_cache=True 是 Hugging Face Transformers 模型启用 KV 缓存的常用参数
                outputs = self.model(input_ids=current_input_ids,
                                     past_key_values=past_key_values,
                                     use_cache=True)  # 确保 use_cache=True

            # 获取最后一个 token 的 logits
            # outputs.logits 的形状是 (batch_size, sequence_length, vocab_size)
            # 当使用 KV 缓存时，对于 current_input_ids，其 sequence_length 通常是 1
            next_token_logits = outputs.logits[:, -1, :]

            # 可选: 应用温度缩放
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature

            # 获取最可能的下一个 token (贪心解码)
            # next_token 的形状需要是 (batch_size, 1) 以便与 output_ids 连接
            next_token = torch.argmax(next_token_logits, dim=-1).unsqueeze(-1)  # unsqueeze(-1) 确保是 (batch, 1)

            # 将新 token 附加到序列
            output_ids = torch.cat([output_ids, next_token], dim=1)

            # 更新 past_key_values 以供下一次迭代使用
            past_key_values = outputs.past_key_values
            # --- KV Cache 修改结束 ---

            # (可选) 打印当前输出 - 注意这会解码整个序列，包括提示
            # 为了性能，在实际应用中可能需要减少打印频率或完全移除
            current_text_full = self.tokenizer.decode(output_ids[0], skip_special_tokens=True)
            # print(f"Step {i + 1}: Generated so far (full): {current_text_full}")

            # 如果生成了 EOS token，则停止
            if self.tokenizer.eos_token_id is not None and next_token.item() == self.tokenizer.eos_token_id:
                print("EOS token generated. Stopping.")
                break

        # 获取最终生成的文本 (仅解码新生成的部分)
        generated_ids = output_ids[0][original_input_length:]
        generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
        print(f"\nFinal generated text (only new part):\n{generated_text}")
        sum_tokens = generated_ids.shape[0]
        print(f"Number of tokens generated: {sum_tokens}")

        return output_ids  # 返回包含提示和生成内容的总 IDs

    # draft 是一个不断进行树状起草的函数，采用预先分配的kv cache 进行起草工作
    @torch.no_grad()
    def draft_single_card_test(self,
                               input_ids: torch.Tensor,
                               nodes_per_layer: int = 20,
                               max_depth: int = 50,
                               ):
        assert input_ids.shape[0] == 1, "Only support batch size 1 for now!"
        # Avoid modifying the input_ids in-place
        input_ids = input_ids.clone()
        # Initialize the past key and value states
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data_list
            current_length_data = self.current_length_data
            # Reset the past key and value states
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.model)
            self.past_key_values = past_key_values
            self.past_key_values_data_list = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        tree_attention_mask = None
        print(self.tokenizer.decode(input_ids[0]))

        # prefill 阶段
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=None,
            tree_attention_mask=tree_attention_mask,
            past_key_values=past_key_values,
            position_ids=None,
        )
        # init_len用于制作掩码
        init_len = input_ids.shape[1]
        self.verified_len = init_len
        verified_len_posi = init_len - 1

        # 设置树所在的设备
        tree = TreeCache(verified_len_posi, outputs[0].device, nodes_per_layer=nodes_per_layer, max_depth=max_depth)
        # cache_manager = CacheManager(world_size=self.world_size,rank=self.rank,device=tree.device,tree=tree,is_drafter=True)
        # decode 阶段，在 decode 阶段，只要没有被完全拒绝，每一次都要处理一层的树节点。
        # 通过 Tree 类进行管理
        debug_queue = []

        input_ids, position_ids, tree_attention_mask, parents = tree.enqueue(outputs[0])
        tree_attention_mask = self.process_tree_mask(tree_attention_mask, init_len)
        # drafter decoding
        j = 0
        start_time = time.perf_counter()
        while True:
            # if self.tokenizer.eos_token_id == input_ids:
            #     break
            # input_ids = input_ids.unsqueeze(0).unsqueeze(0)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=None,
                tree_attention_mask=tree_attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
            # 测试回滚效果
            if tree.size >= 20:
                tokens, index = tree.pick_path_for_test()
                tensor1 = torch.tensor(len(index), device='cuda').unsqueeze(0)
                tensor2 = torch.tensor(799, device='cuda').unsqueeze(0)
                tensor3 = torch.tensor(index, device='cuda')
                buffer = torch.cat([tensor1, tensor2, tensor3], dim=-1)
                outputs = self._verified_update(tree,
                                                buffer,
                                                outputs)

                debug_queue.extend(tokens)

            # outputs[0]： 表示的是 logits
            # 第一次推理节点的维度为 size(1,23,32000)
            # size(batch_size, seq_len, vocab_size)
            # 可以根据 seq_len 来判断当前处理情况是一层树，还是只是正常推理
            input_ids, position_ids, tree_attention_mask, parents = tree.enqueue(outputs[0])
            tree_attention_mask = self.process_tree_mask(tree_attention_mask, self.verified_len)

            # candidates_id.append(input_ids[0][1].item())
            # print(self.tokenizer.decode(input_ids[0]))
            print(f"the best candidates are \n{self.tokenizer.decode(debug_queue)}")
            print(f"the token_ids are {debug_queue}")
            print(f"the total len is {len(debug_queue)}")
            print(f"{j}..{(time.perf_counter() - start_time)}............")
            j += 1

    # draft 是一个不断进行树状起草的函数，采用预先分配的kv cache 进行起草工作
    @torch.no_grad()
    def draft_single_card_test_qwen(self,
                               input_ids: torch.Tensor,
                               nodes_per_layer: int = 20,
                               max_depth: int = 50,
                               ):
        assert input_ids.shape[0] == 1, "Only support batch size 1 for now!"
        # Avoid modifying the input_ids in-place
        input_ids = input_ids.clone()
        # Initialize the past key and value states
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data_list
            current_length_data = self.current_length_data
            # Reset the past key and value states
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.model)
            self.past_key_values = past_key_values
            self.past_key_values_data_list = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        tree_attention_mask = None
        print(self.tokenizer.decode(input_ids[0]))

        # prefill 阶段
        outputs = self.model(
            input_ids=input_ids,
            # attention_mask=tree_attention_mask,
            past_key_values=past_key_values,
            cache_position=None,
            use_cache=False,
        )
        # init_len用于制作掩码
        init_len = input_ids.shape[1]
        self.verified_len = init_len
        verified_len_posi = init_len - 1

        # 设置树所在的设备
        tree = TreeCache(verified_len_posi, outputs[0].device, nodes_per_layer=nodes_per_layer, max_depth=max_depth)
        # cache_manager = CacheManager(world_size=self.world_size,rank=self.rank,device=tree.device,tree=tree,is_drafter=True)
        # decode 阶段，在 decode 阶段，只要没有被完全拒绝，每一次都要处理一层的树节点。
        # 通过 Tree 类进行管理
        debug_queue = []

        input_ids, position_ids, tree_attention_mask, parents = tree.enqueue(outputs[0])
        # position_ids = position_ids.unsqueeze(0)
        tree_attention_mask = self.process_tree_mask(tree_attention_mask, init_len)
        # drafter decoding
        j = 0
        start_time = time.perf_counter()
        while True:
            # if self.tokenizer.eos_token_id == input_ids:
            #     break
            # input_ids = input_ids.unsqueeze(0).unsqueeze(0)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=tree_attention_mask,
                past_key_values=past_key_values,
                position_ids=position_ids.unsqueeze(0),
                cache_position=position_ids,
                use_cache=True,
            )
            # 测试回滚效果
            if tree.size >= 2:
                tokens, index = tree.pick_path_for_test()
                tensor1 = torch.tensor(len(index), device='cuda').unsqueeze(0)
                tensor2 = torch.tensor(0, device='cuda').unsqueeze(0)
                tensor3 = torch.tensor(index, device='cuda')
                buffer = torch.cat([tensor1, tensor2, tensor3], dim=-1)
                outputs = self._verified_update(tree,
                                                buffer,
                                                outputs)

                debug_queue.extend(tokens)

            # outputs[0]： 表示的是 logits
            # 第一次推理节点的维度为 size(1,23,32000)
            # size(batch_size, seq_len, vocab_size)
            # 可以根据 seq_len 来判断当前处理情况是一层树，还是只是正常推理
            input_ids, position_ids, tree_attention_mask, parents = tree.enqueue(outputs[0])
            # position_ids = position_ids.unsqueeze(0)
            tree_attention_mask = self.process_tree_mask(tree_attention_mask, self.verified_len)

            # candidates_id.append(input_ids[0][1].item())
            # print(self.tokenizer.decode(input_ids[0]))
            print(f"the best candidates are \n{self.tokenizer.decode(debug_queue)}")
            print(f"the token_ids are {debug_queue}")
            print(f"the total len is {len(debug_queue)}")
            print(f"{j}..{(time.perf_counter() - start_time)}............")
            j += 1


    @torch.no_grad()
    def standard_speculative_decoding(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.assistant_model is None:
            raise RuntimeError(
                "assistant model is not loaded. Please set `--eval_mode speculative` "
                "and provide a draft model via `--draft_models`."
            )

        input_ids = input_ids.clone().to(self.device)
        init_len = input_ids.shape[1]
        max_length = init_len + self.max_tokens
        use_sampling = self._use_sampling()
        eos_id = self.tokenizer.eos_token_id
        num_assistant_tokens = max(
            1,
            int(getattr(self.parser_args, "speculative_num_assistant_tokens", 1)),
        )
        assistant_conf_threshold = float(
            getattr(self.parser_args, "assistant_confidence_threshold", 0.0)
        )

        if use_sampling:
            color_print(
                "[speculative-cache] sampling mode enabled; acceptance check is greedy-style parity.",
                3,
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        start = time.perf_counter()

        generated_ids = input_ids.clone()
        committed_len = generated_ids.shape[1]

        target_past, target_next_logits = self._spec_prefill_with_cache(self.model, generated_ids)
        assistant_past, assistant_next_logits = self._spec_prefill_with_cache(self.assistant_model, generated_ids)
        target_cache_len = committed_len
        assistant_cache_len = committed_len

        proposed_total = 0
        accepted_total = 0
        target_steps = 0
        rollback_rounds = 0
        rollback_tokens = 0

        while generated_ids.shape[1] < max_length:
            remain = max_length - generated_ids.shape[1]
            draft_len_limit = min(num_assistant_tokens, remain)

            # 1) Assistant drafts up to K tokens with its own cache.
            draft_tokens = []
            for _ in range(draft_len_limit):
                if assistant_conf_threshold > 0.0 and len(draft_tokens) > 0:
                    confidence = torch.softmax(assistant_next_logits[:, -1, :], dim=-1).max().item()
                    if confidence < assistant_conf_threshold:
                        break
                draft_next = self._select_next_token(assistant_next_logits)
                draft_tokens.append(draft_next)
                assistant_past, assistant_next_logits, assistant_cache_len = self._spec_step_with_cache(
                    self.assistant_model,
                    draft_next,
                    assistant_past,
                    assistant_cache_len,
                )
                if eos_id is not None and int(draft_next.item()) == eos_id:
                    break

            drafted = len(draft_tokens)
            if drafted == 0:
                break

            draft_tokens = torch.cat(draft_tokens, dim=-1)
            proposed = drafted
            proposed_total += proposed

            # 2) Target verifies drafted tokens step-by-step with cache.
            target_steps += 1
            accepted_this_round = 0
            mismatch_token = None
            mismatch_found = False
            for i in range(proposed):
                candidate_token = self._select_next_token(target_next_logits)
                drafted_token = draft_tokens[:, i:i + 1]
                if torch.equal(candidate_token, drafted_token):
                    accepted_this_round += 1
                    target_past, target_next_logits, target_cache_len = self._spec_step_with_cache(
                        self.model,
                        drafted_token,
                        target_past,
                        target_cache_len,
                    )
                else:
                    mismatch_token = candidate_token
                    mismatch_found = True
                    break

            # 3) Commit accepted draft prefix.
            self.inference_data.add_acc(accepted_this_round)
            if accepted_this_round > 0:
                generated_ids = torch.cat(
                    [generated_ids, draft_tokens[:, :accepted_this_round]],
                    dim=-1,
                )
                accepted_total += accepted_this_round
                committed_len = generated_ids.shape[1]
                if eos_id is not None and int(generated_ids[0, -1].item()) == eos_id:
                    break

            if mismatch_found:
                # Reject remaining assistant draft tokens and rollback assistant cache.
                rollback_rounds += 1
                rollback_tokens += (proposed - accepted_this_round)
                assistant_past = self._truncate_past_key_values_generic(assistant_past, committed_len)
                assistant_cache_len = committed_len

                if generated_ids.shape[1] < max_length:
                    generated_ids = torch.cat([generated_ids, mismatch_token], dim=-1)
                    committed_len = generated_ids.shape[1]
                    if eos_id is not None and int(generated_ids[0, -1].item()) == eos_id:
                        break
                    # Advance both caches with the correction token.
                    target_past, target_next_logits, target_cache_len = self._spec_step_with_cache(
                        self.model,
                        mismatch_token,
                        target_past,
                        target_cache_len,
                    )
                    assistant_past, assistant_next_logits, assistant_cache_len = self._spec_step_with_cache(
                        self.assistant_model,
                        mismatch_token,
                        assistant_past,
                        assistant_cache_len,
                    )
                continue

            # 4) If all drafted tokens are accepted, append one bonus target token.
            if generated_ids.shape[1] >= max_length:
                break
            bonus_token = self._select_next_token(target_next_logits)
            generated_ids = torch.cat([generated_ids, bonus_token], dim=-1)
            committed_len = generated_ids.shape[1]
            if eos_id is not None and int(generated_ids[0, -1].item()) == eos_id:
                break
            target_past, target_next_logits, target_cache_len = self._spec_step_with_cache(
                self.model,
                bonus_token,
                target_past,
                target_cache_len,
            )
            assistant_past, assistant_next_logits, assistant_cache_len = self._spec_step_with_cache(
                self.assistant_model,
                bonus_token,
                assistant_past,
                assistant_cache_len,
            )

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        gap = time.perf_counter() - start

        new_tokens = max(0, generated_ids.shape[1] - init_len)
        accept_rate = (
            float(accepted_total) / float(proposed_total)
            if proposed_total > 0
            else 0.0
        )
        color_print(
            "[speculative-cache] "
            f"do_sample={use_sampling}, "
            f"k={num_assistant_tokens}, "
            f"target_steps={target_steps}, "
            f"proposed={proposed_total}, "
            f"accepted={accepted_total}, "
            f"rollback_rounds={rollback_rounds}, "
            f"rollback_tokens={rollback_tokens}, "
            f"assistant_confidence_threshold={assistant_conf_threshold}, "
            f"accept_rate={accept_rate:.4f}",
            3,
        )
        generated_text = self.tokenizer.decode(
            generated_ids[0][init_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        print(generated_text)
        # print(self.inference_data.get_inference_data())
        if gap > 0:
            color_print(f"total time is {gap} \n tokens per sec is {new_tokens / gap}")
        return generated_ids

    @torch.no_grad
    def autoregressive_decoding(self,input_ids: torch.Tensor):
        input_ids = input_ids.clone().to(self.device)
        init_len = input_ids.shape[1]
        generate_ids = input_ids.clone()
        model_type = str(getattr(getattr(self.model, "config", None), "model_type", "")).lower()
        use_qwen_native_cache = self.is_qwen and ("qwen" in model_type)

        # Qwen path: use native Transformers cache semantics.
        if use_qwen_native_cache:
            attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=input_ids.device)
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            past_key_values = outputs.past_key_values if hasattr(outputs, "past_key_values") else outputs[1]
            if past_key_values is None:
                raise RuntimeError(
                    "Qwen native-cache path expected `outputs.past_key_values`, but got None. "
                    "Please ensure the loaded model supports `use_cache=True`."
                )

            input_ids = self._select_next_token(logits)
            generate_ids = torch.cat([generate_ids, input_ids], dim=-1)
            attention_mask = torch.cat(
                [attention_mask, torch.ones((attention_mask.size(0), 1), dtype=attention_mask.dtype, device=attention_mask.device)],
                dim=-1,
            )

            start = time.perf_counter()
            while generate_ids.shape[1] - init_len < self.max_tokens:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
                past_key_values = outputs.past_key_values if hasattr(outputs, "past_key_values") else outputs[1]

                input_ids = self._select_next_token(logits)
                generate_ids = torch.cat([generate_ids, input_ids], dim=-1)
                attention_mask = torch.cat(
                    [attention_mask, torch.ones((attention_mask.size(0), 1), dtype=attention_mask.dtype, device=attention_mask.device)],
                    dim=-1,
                )
                if self.tokenizer.eos_token_id is not None and input_ids[0][0].item() == self.tokenizer.eos_token_id:
                    break

            end = time.perf_counter()
            gap = end - start
            generated_text = self.tokenizer.decode(
                generate_ids[0][init_len:],
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )
            print(generated_text)
            color_print(f"total time is {gap} \n tokens per sec is {(generate_ids.shape[1]- init_len)/gap}")
            return generate_ids

        # Llama path: keep project-specific preallocated KV cache workflow.
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data_list
            current_length_data = self.current_length_data
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.model)
            self.past_key_values = past_key_values
            self.past_key_values_data_list = past_key_values_data
            self.current_length_data = current_length_data

        outputs = self.model(
            input_ids=input_ids,
            past_key_values=past_key_values,
        )
        logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
        input_ids = self._select_next_token(logits)
        generate_ids = torch.cat([generate_ids, input_ids], dim=-1)

        start = time.perf_counter()
        while generate_ids.shape[1] - init_len < self.max_tokens:
            outputs = self.model(
                input_ids=input_ids,
                past_key_values=past_key_values,
            )
            logits = outputs.logits if hasattr(outputs, "logits") else outputs[0]
            input_ids = self._select_next_token(logits)
            generate_ids = torch.cat([generate_ids, input_ids], dim=-1)
            if self.tokenizer.eos_token_id is not None and input_ids[0][0].item() == self.tokenizer.eos_token_id:
                break

        generated_text = self.tokenizer.decode(
            generate_ids[0][init_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        print(generated_text)
        end = time.perf_counter()
        gap = end - start
        color_print(f"total time is {gap} \n tokens per sec is {(generate_ids.shape[1]- init_len)/gap}")
        return generate_ids

    # draft 是一个不断进行树状起草的函数，采用预先分配的kv cache 进行起草工作
    @torch.no_grad()
    def draft(self,
              input_ids: torch.Tensor,
              nodes_per_layer: int = 20,
              max_depth: int = 50,
              ):
        assert input_ids.shape[0] == 1, "Only support batch size 1 for now!"
        # Avoid modifying the input_ids in-place
        input_ids = input_ids.clone()
        # Initialize the past key and value states
        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data_list
            current_length_data = self.current_length_data
            # Reset the past key and value states
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.model)
            self.past_key_values = past_key_values
            self.past_key_values_data_list = past_key_values_data
            self.current_length_data = current_length_data

        input_len = input_ids.shape[1]
        tree_attention_mask = None
        # print(self.tokenizer.decode(input_ids[0]))
        recv_buffer = torch.zeros(max_depth + 2, device=self.device, dtype=torch.int)
        # prefill 阶段
        if self.is_llama:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=None,
                tree_attention_mask=tree_attention_mask,
                past_key_values=past_key_values,
                position_ids=None,
            )
        elif self.is_qwen:
            outputs = self.model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
        # init_len用于制作掩码
        init_len = input_ids.shape[1]
        self.verified_len = init_len
        verified_len_posi = init_len - 1

        # 设置树所在的设备
        tree = TreeCache(verified_len_posi, outputs[0].device, nodes_per_layer=nodes_per_layer, max_depth=max_depth)
        # cache_manager = CacheManager(world_size=self.world_size,rank=self.rank,device=tree.device,tree=tree,is_drafter=True)
        # decode 阶段，在 decode 阶段，只要没有被完全拒绝，每一次都要处理一层的树节点。
        # 通过 Tree 类进行管理
        input_ids, position_ids, tree_attention_mask, parents = tree.enqueue(outputs[0])
        tree_attention_mask = self.process_tree_mask(tree_attention_mask, init_len)
        # drafter decoding
        max_tokens = self.max_tokens + init_len
        while self.verified_len < max_tokens:
            if self.is_llama:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=None,
                    tree_attention_mask=tree_attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                )
            elif self.is_qwen:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=tree_attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids.unsqueeze(0),
                    cache_position=position_ids,
                    use_cache=True,
                )
            self.drafter_forward_time += 1

            # if cache_manager.is_update:
            #     # we need to update the tree buffer
            #     with cache_manager.lock:
            #         outputs = self._verified_update(tree,cache_manager.recv_buffer,outputs)
            #         cache_manager.is_update = False
            if self.drafter_forward_time % self.communication_ratio == 0:
                # communication with target model

                dist.send(tree.get_send_msg_for_drafter(), Config.TARGET_MODEL_RANK)
                dist.recv(recv_buffer, src=Config.TARGET_MODEL_RANK)

                length = int(recv_buffer[0].item())
                if length == -1 :
                    return
                outputs = self._verified_update(tree,recv_buffer, length,outputs)

            # outputs[0]： 表示的是 logits
            # 第一次推理节点的维度为 size(1,23,32000)
            # size(batch_size, seq_len, vocab_size)
            # 可以根据 seq_len 来判断当前处理情况是一层树，还是只是正常推理
            input_ids, position_ids, tree_attention_mask, parents = tree.enqueue(outputs[0])
            tree_attention_mask = self.process_tree_mask(tree_attention_mask, self.verified_len)


    @torch.no_grad()
    def decoding_with_cache_profile(self,
                            input_ids: torch.Tensor,
                            nodes_per_layer: int = 20,
                            max_depth: int = 50):
        '''
        decoding with tree_cache for target model
        Returns:

        '''
        assert input_ids.shape[0] == 1, "Only support batch size 1 for now!"
        self.verified_len = input_ids.shape[1]
        # create tree ,start recv cache
        tree_buffer = TreeCache(input_ids.shape[1], self.device, nodes_per_layer, max_depth)

        cache_manager = CacheManager(self.world_size, self.rank, self.device, tree_buffer, is_target_model=True)

        # prefill phase merged into decoding phase
        init_len = input_ids.shape[1]
        model = KVCacheModel(
            self.model,
            init_input_len=init_len,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        # Initialize the past key and value states
        # input_ids = model.generate(input_ids)
        # decode phase
        output_token_ids = input_ids.clone()
        # 在第一次进行 decode 过程先查询 cache
        query_flag = torch.zeros(1, device=model.device, dtype=torch.int)
        dist.isend(query_flag, dst=Config.DRAFTER_RANK)
        cache_manager.recv_buffer_for_target_model()
        cache_manager.update_cache_for_target_model()
        hit_cache = True
        send_verified_index_buffer = torch.zeros(tree_buffer.buffer_capacity + 2, device=self.device, dtype=torch.int)
        start = time.perf_counter()
        max_length = 1000
        while output_token_ids.shape[1] < max_length:
            if hit_cache is False:
                # 被拒绝重新请求 cache
                color_print(f"hit_cache is {hit_cache}", self.rank)
                with self.inference_data.communication_timer:
                    dist.send(query_flag, dst=Config.DRAFTER_RANK)
                    cache_manager.recv_buffer_for_target_model()
                    cache_manager.update_cache_for_target_model()
            with self.inference_data.communication_timer:
                # prefetch next tree snapshot while generating current step
                cache_manager.recv_buffer_for_target_model()
            # 1. query cache
            with self.inference_data.verification_timer:
                best_candidates, picked_index, root_index = cache_manager.query_cache()
                best_candidates = best_candidates.unsqueeze(0)
                # 2. decode with cache
                if model._past_key_values is None:
                    best_candidates = torch.cat([input_ids, best_candidates], dim=-1)
                else:
                    best_candidates = torch.cat([new_sample_token.unsqueeze(0), best_candidates], dim=-1)
            with self.inference_data.generate_timer:
                token_ids = model.generate(best_candidates)
                time.sleep(100)

            # [debug]
            # 1d token_ids
            # 保存输出
            output_token_ids = torch.cat([output_token_ids, token_ids.unsqueeze(0)], dim=-1)
            color_print(f"target model {self.tokenizer.decode(output_token_ids[0])}",5)
            # tokens_ids is 1-d tensor
            # 3. check if all verified tokens in cache
            # let me clear: what is accept and reject?
            # as long as all the tokens_ids are in tree_buffer, that means accept .the other will be rejection
            # 3.1 update tree buffer
            correct_ids_index_path: torch.Tensor = picked_index[:token_ids.shape[0] - 1]
            new_sample_token = token_ids[-1].unsqueeze(0)
            color_print(f"token_id is {token_ids}",5)
            with self.inference_data.communication_timer:
                cache_manager.update_cache_for_target_model()
            with self.inference_data.verification_timer:
                hit_cache = cache_manager.update_tree_buffer(correct_ids_index_path, new_sample_token,
                                                             root_index=root_index)
                # hit_cache 如果不为 false 则其为 一个 tensor 里面表示 new_token_idx
                if hit_cache is not False:
                    # 命中cache
                    #   3.1 acc (could find a path in cache)
                    seq_len = token_ids.new_tensor([token_ids.shape[0]], dtype=torch.int)
                    pad = token_ids.new_tensor([-1], dtype=torch.int)
                    send_msg = torch.cat([seq_len, pad, correct_ids_index_path, hit_cache], dim=-1).to(torch.int)
                    self.inference_data.add_acc(token_ids.shape[0] - 1)
                else:
                    # 未命中，发送格式
                    # index[0] = -1 序列被拒绝
                    # index[1] 被拒绝后的token
                    #   3.2 reject  (could not find a path in cache)
                    seq_len = token_ids.new_tensor([correct_ids_index_path.shape[0]], dtype=torch.int)
                    send_msg = torch.cat([seq_len, new_sample_token, correct_ids_index_path], dim=-1).to(torch.int)
                    self.inference_data.add_acc(correct_ids_index_path.shape[0])
                    self.inference_data.add_reject()

            # 4. isend message including index info to drafter
            color_print(f" send msg is {send_msg}",2)
            send_verified_index_buffer[0:send_msg.shape[0]].copy_(send_msg)
            # dist.send(send_msg, dst=Config.DRAFTER_RANK)
            with self.inference_data.communication_timer:
                dist.send(send_verified_index_buffer, dst=Config.DRAFTER_RANK)
            # currently send a 1-d tensor todo to align the dim with the receiver
            # after the last communication , check if to end. 一定在这个位置 check，要不然会不正常结束
            if self.tokenizer.eos_token_id is not None and torch.any(token_ids == self.tokenizer.eos_token_id):
                break
            # 5.  rollback kv_cache 不能算上 新 sample 出来的token
            with self.inference_data.verification_timer:
                model.rollback(output_token_ids.shape[1] - 1)
            color_print(
                f"tokens/s is {(output_token_ids.shape[1] - init_len) / (time.perf_counter() - start)}\n output_len is {output_token_ids.shape[1]}",
                5)
        self.inference_data.get_inference_data(is_store=True,
                                               file_path='/home/TreeDecoding/benchmark/exp/test/test.jsonl')
        print(f"outputs are {self.tokenizer.decode(output_token_ids[0])}")
        return output_token_ids

    @torch.no_grad()
    def decoding_with_cache_sycn(self,
                                 input_ids: torch.Tensor,
                                 nodes_per_layer: int = 20,
                                 max_depth: int = 50):
        '''
        decoding with tree_cache for target model
        Returns:

        '''
        assert input_ids.shape[0] == 1, "Only support batch size 1 for now!"
        self.verified_len = input_ids.shape[1]
        # create tree ,start recv cache
        tree_buffer = TreeCache(input_ids.shape[1], self.device, nodes_per_layer, max_depth)

        eos_id = self.tokenizer.eos_token_id

        # prefill phase merged into decoding phase
        init_len = input_ids.shape[1]
        model = KVCacheModel(
            self.model,
            init_input_len=init_len,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        # Initialize the past key and value states
        # input_ids = model.generate(input_ids)
        # decode phase
        output_token_ids = input_ids.clone()

        send_verified_index_buffer = torch.zeros(tree_buffer.buffer_capacity + 2, device=self.device, dtype=torch.int)
        start = time.perf_counter()
        max_length = self.max_tokens + init_len
        best_candidates = input_ids.clone()
        picked_index = torch.empty(0, device=self.device, dtype=torch.int)
        root_index = -1
        while output_token_ids.shape[1] < max_length:
            # 1. decode
            token_ids = model.generate(best_candidates)
            dist.recv(self.combination_buffer, src=Config.DRAFTER_RANK)
            tree_buffer.update_cache_for_target_model(self.combination_buffer)
            # 保存输出
            output_token_ids = torch.cat([output_token_ids, token_ids.unsqueeze(0)], dim=-1)
            # 3.1 update tree buffer
            correct_ids_index_path: torch.Tensor = picked_index[:token_ids.shape[0] - 1]
            new_sample_token = token_ids[-1].unsqueeze(0)
            hit_cache = tree_buffer.verified_update_for_target_model(correct_ids_index_path, new_sample_token,
                                                         root_index=root_index)
            # hit_cache 如果不为 false 则其为 一个 tensor 里面表示 new_token_idx
            if hit_cache is not False:
                # 命中cache
                #   3.1 acc (could find a path in cache)
                seq_len = token_ids.new_tensor([token_ids.shape[0]], dtype=torch.int)
                pad = token_ids.new_tensor([-1], dtype=torch.int)
                send_msg = torch.cat([seq_len, pad, correct_ids_index_path, hit_cache], dim=-1).to(torch.int)
                self.inference_data.add_acc(token_ids.shape[0] - 1)
            else:
                # 未命中，发送格式
                # index[0] = -1 序列被拒绝
                # index[1] 被拒绝后的token
                #   3.2 reject  (could not find a path in cache)
                seq_len = token_ids.new_tensor([correct_ids_index_path.shape[0]], dtype=torch.int)
                send_msg = torch.cat([seq_len, new_sample_token, correct_ids_index_path], dim=-1).to(torch.int)
                self.inference_data.add_acc(correct_ids_index_path.shape[0])
                self.inference_data.add_reject()
            if eos_id is not None and torch.any(token_ids == eos_id).any().item():
                send_verified_index_buffer[0] = -1
                dist.send(send_verified_index_buffer, dst=Config.DRAFTER_RANK)
                break
            send_verified_index_buffer[0:send_msg.shape[0]].copy_(send_msg)
            # dist.send(send_msg, dst=Config.DRAFTER_RANK)
            dist.send(send_verified_index_buffer, dst=Config.DRAFTER_RANK)

            # 5.  rollback kv_cache 不能算上 新 sample 出来的token
            model.rollback(output_token_ids.shape[1] - 1)
            best_candidates, picked_index, root_index = tree_buffer.get_candidates_for_target_model()
            best_candidates = best_candidates.unsqueeze(0)
            best_candidates = torch.cat([new_sample_token.unsqueeze(0), best_candidates], dim=-1)

        # color_print(
        #     f"tokens/s is {(output_token_ids.shape[1] - init_len) / (time.perf_counter() - start)}\n exe time is {time.perf_counter() - start}\n new output_len is {output_token_ids.shape[1] - init_len}",
        #     5)
        #
        # print(f"outputs are {self.tokenizer.decode(output_token_ids[0])}")
        return output_token_ids

    @torch.no_grad()
    def draft_profile_overhead(self,
                               input_ids: torch.Tensor,
                               nodes_per_layer: int = 20,
                               max_depth: int = 50) -> None:
        assert input_ids.shape[0] == 1, "Only support batch size 1 for now!"
        input_ids = input_ids.clone()
        stats = self._new_overhead_stats(
            role="drafter",
            rank=self.rank,
            communication_ratio=self.communication_ratio,
            nodes_per_layer=nodes_per_layer,
            max_depth=max_depth,
        )
        profile_start = time.perf_counter()

        if hasattr(self, "past_key_values"):
            past_key_values = self.past_key_values
            past_key_values_data = self.past_key_values_data_list
            current_length_data = self.current_length_data
            current_length_data.zero_()
        else:
            (
                past_key_values,
                past_key_values_data,
                current_length_data,
            ) = initialize_past_key_values(self.model)
            self.past_key_values = past_key_values
            self.past_key_values_data_list = past_key_values_data
            self.current_length_data = current_length_data

        tree_attention_mask = None
        recv_buffer = torch.zeros(max_depth + 2, device=self.device, dtype=torch.int)
        ready_recv = torch.zeros(1, device=self.device, dtype=torch.int)
        ready_ack = torch.zeros(1, device=self.device, dtype=torch.int)

        t0 = self._profile_clock_start()
        if self.is_llama:
            outputs = self.model(
                input_ids=input_ids,
                attention_mask=None,
                tree_attention_mask=tree_attention_mask,
                past_key_values=past_key_values,
                position_ids=None,
            )
        elif self.is_qwen:
            outputs = self.model(
                input_ids=input_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
        else:
            raise RuntimeError("Unsupported model type for profiling.")
        stats["model_time"] += self._profile_clock_end(t0)

        init_len = input_ids.shape[1]
        self.verified_len = init_len
        verified_len_posi = init_len - 1

        t0 = self._profile_clock_start()
        tree = TreeCache(verified_len_posi, outputs[0].device, nodes_per_layer=nodes_per_layer, max_depth=max_depth)
        input_ids, position_ids, tree_attention_mask, parents = tree.enqueue(outputs[0])
        tree_attention_mask = self.process_tree_mask(tree_attention_mask, init_len)
        stats["tree_time"] += self._profile_clock_end(t0)

        max_tokens = self.max_tokens + init_len
        while self.verified_len < max_tokens:
            t0 = self._profile_clock_start()
            if self.is_llama:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=None,
                    tree_attention_mask=tree_attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids,
                )
            elif self.is_qwen:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=tree_attention_mask,
                    past_key_values=past_key_values,
                    position_ids=position_ids.unsqueeze(0),
                    cache_position=position_ids,
                    use_cache=True,
                )
            stats["model_time"] += self._profile_clock_end(t0)
            self.drafter_forward_time += 1

            if self.drafter_forward_time % self.communication_ratio == 0:
                stats["cycles"] += 1
                stats["wait_time"] += self._profile_sync_drafter(
                    Config.TARGET_MODEL_RANK,
                    ready_recv,
                    ready_ack,
                )

                t0 = self._profile_clock_start()
                send_msg = tree.get_send_msg_for_drafter()
                stats["tree_time"] += self._profile_clock_end(t0)

                t0 = self._profile_clock_start()
                dist.send(send_msg, Config.TARGET_MODEL_RANK)
                stats["comm_time"] += self._profile_clock_end(t0)

                t0 = self._profile_clock_start()
                dist.recv(recv_buffer, src=Config.TARGET_MODEL_RANK)
                stats["wait_time"] += self._profile_clock_end(t0)

                length = int(recv_buffer[0].item())
                if length == -1:
                    break
                outputs = self._verified_update_profile_overhead(
                    tree=tree,
                    correct_ids_index_path=recv_buffer,
                    length=length,
                    outputs=outputs,
                    stats=stats,
                )

            t0 = self._profile_clock_start()
            input_ids, position_ids, tree_attention_mask, parents = tree.enqueue(outputs[0])
            tree_attention_mask = self.process_tree_mask(tree_attention_mask, self.verified_len)
            stats["tree_time"] += self._profile_clock_end(t0)

        stats["wall_time"] = time.perf_counter() - profile_start
        tracked = (
            stats["model_time"]
            + stats["tree_time"]
            + stats["comm_time"]
            + stats["wait_time"]
            + stats["misc_time"]
        )
        stats["other_time"] = max(0.0, stats["wall_time"] - tracked)
        self._flush_overhead_stats(stats)

    @torch.no_grad()
    def decoding_with_cache_sycn_profile_overhead(self,
                                                  input_ids: torch.Tensor,
                                                  nodes_per_layer: int = 20,
                                                  max_depth: int = 50):
        assert input_ids.shape[0] == 1, "Only support batch size 1 for now!"
        stats = self._new_overhead_stats(
            role="target",
            rank=self.rank,
            communication_ratio=self.communication_ratio,
            nodes_per_layer=nodes_per_layer,
            max_depth=max_depth,
        )
        profile_start = time.perf_counter()
        self.verified_len = input_ids.shape[1]

        t0 = self._profile_clock_start()
        tree_buffer = TreeCache(input_ids.shape[1], self.device, nodes_per_layer, max_depth)
        stats["tree_time"] += self._profile_clock_end(t0)

        eos_id = self.tokenizer.eos_token_id
        init_len = input_ids.shape[1]
        model = KVCacheModel(
            self.model,
            init_input_len=init_len,
            temperature=self.temperature,
            top_k=self.top_k,
            top_p=self.top_p,
        )
        output_token_ids = input_ids.clone()
        send_verified_index_buffer = torch.zeros(tree_buffer.buffer_capacity + 2, device=self.device, dtype=torch.int)
        ready_send = torch.zeros(1, device=self.device, dtype=torch.int)
        ready_ack = torch.zeros(1, device=self.device, dtype=torch.int)

        start = time.perf_counter()
        max_length = self.max_tokens + init_len
        best_candidates = input_ids.clone()
        picked_index = torch.empty(0, device=self.device, dtype=torch.int)
        root_index = -1

        while output_token_ids.shape[1] < max_length:
            t0 = self._profile_clock_start()
            token_ids = model.generate(best_candidates)
            stats["model_time"] += self._profile_clock_end(t0)

            stats["cycles"] += 1
            stats["wait_time"] += self._profile_sync_target(
                Config.DRAFTER_RANK,
                ready_send,
                ready_ack,
                int(stats["cycles"]),
            )

            t0 = self._profile_clock_start()
            dist.recv(self.combination_buffer, src=Config.DRAFTER_RANK)
            stats["wait_time"] += self._profile_clock_end(t0)

            t0 = self._profile_clock_start()
            tree_buffer.update_cache_for_target_model(self.combination_buffer)
            stats["tree_time"] += self._profile_clock_end(t0)

            t0 = self._profile_clock_start()
            output_token_ids = torch.cat([output_token_ids, token_ids.unsqueeze(0)], dim=-1)
            correct_ids_index_path: torch.Tensor = picked_index[:token_ids.shape[0] - 1]
            new_sample_token = token_ids[-1].unsqueeze(0)
            stats["misc_time"] += self._profile_clock_end(t0)

            t0 = self._profile_clock_start()
            hit_cache = tree_buffer.verified_update_for_target_model(
                correct_ids_index_path,
                new_sample_token,
                root_index=root_index,
            )
            stats["tree_time"] += self._profile_clock_end(t0)

            if hit_cache is not False:
                t0 = self._profile_clock_start()
                seq_len = token_ids.new_tensor([token_ids.shape[0]], dtype=torch.int)
                pad = token_ids.new_tensor([-1], dtype=torch.int)
                send_msg = torch.cat([seq_len, pad, correct_ids_index_path, hit_cache], dim=-1).to(torch.int)
                self.inference_data.add_acc(token_ids.shape[0] - 1)
                stats["misc_time"] += self._profile_clock_end(t0)
            else:
                t0 = self._profile_clock_start()
                seq_len = token_ids.new_tensor([correct_ids_index_path.shape[0]], dtype=torch.int)
                send_msg = torch.cat([seq_len, new_sample_token, correct_ids_index_path], dim=-1).to(torch.int)
                self.inference_data.add_acc(correct_ids_index_path.shape[0])
                self.inference_data.add_reject()
                stats["misc_time"] += self._profile_clock_end(t0)

            t0 = self._profile_clock_start()
            if eos_id is not None and torch.any(token_ids == eos_id).any().item():
                send_verified_index_buffer[0] = -1
                stats["misc_time"] += self._profile_clock_end(t0)
                t0 = self._profile_clock_start()
                dist.send(send_verified_index_buffer, dst=Config.DRAFTER_RANK)
                stats["comm_time"] += self._profile_clock_end(t0)
                break
            stats["misc_time"] += self._profile_clock_end(t0)

            t0 = self._profile_clock_start()
            send_verified_index_buffer[0:send_msg.shape[0]].copy_(send_msg)
            stats["misc_time"] += self._profile_clock_end(t0)
            t0 = self._profile_clock_start()
            dist.send(send_verified_index_buffer, dst=Config.DRAFTER_RANK)
            stats["comm_time"] += self._profile_clock_end(t0)

            t0 = self._profile_clock_start()
            model.rollback(output_token_ids.shape[1] - 1)
            stats["model_time"] += self._profile_clock_end(t0)

            t0 = self._profile_clock_start()
            best_candidates, picked_index, root_index = tree_buffer.get_candidates_for_target_model()
            best_candidates = best_candidates.unsqueeze(0)
            best_candidates = torch.cat([new_sample_token.unsqueeze(0), best_candidates], dim=-1)
            stats["tree_time"] += self._profile_clock_end(t0)

        color_print(
            f"tokens/s is {(output_token_ids.shape[1] - init_len) / (time.perf_counter() - start)}\n exe time is {time.perf_counter() - start}\n new output_len is {output_token_ids.shape[1] - init_len}",
            5)

        stats["wall_time"] = time.perf_counter() - profile_start
        tracked = (
            stats["model_time"]
            + stats["tree_time"]
            + stats["comm_time"]
            + stats["wait_time"]
            + stats["misc_time"]
        )
        stats["other_time"] = max(0.0, stats["wall_time"] - tracked)
        self._flush_overhead_stats(stats)

        print(f"outputs are {self.tokenizer.decode(output_token_ids[0])}")
        return output_token_ids

    def _verified_update_profile_overhead(self,
                                          tree: TreeCache,
                                          correct_ids_index_path: torch.Tensor,
                                          length: int,
                                          outputs,
                                          stats: Dict[str, float]):
        flag = int(correct_ids_index_path[1].item())
        correct_ids_index_path = correct_ids_index_path[2:length + 2]

        if flag != -1:
            t0 = self._profile_clock_start()
            self._rollback_kv_cache(correct_ids_index_path, tree.nodes_per_layer, is_reject=True)
            stats["tree_time"] += self._profile_clock_end(t0)
            input_id = torch.tensor(flag, dtype=torch.int, device=self.device).unsqueeze(0).unsqueeze(0)

            t0 = self._profile_clock_start()
            if self.is_qwen:
                token_pos = torch.tensor([self.verified_len], dtype=torch.long, device=self.device)
                outputs = self.model(
                    input_ids=input_id,
                    past_key_values=self.past_key_values,
                    position_ids=token_pos.unsqueeze(0),
                    cache_position=token_pos,
                    use_cache=True,
                )
            else:
                outputs = self.model(
                    input_ids=input_id,
                    past_key_values=self.past_key_values,
                )
            stats["model_time"] += self._profile_clock_end(t0)
            self.drafter_forward_time += 1

            t0 = self._profile_clock_start()
            tree.verified_update(correct_ids_index_path, is_reject=True)
            stats["tree_time"] += self._profile_clock_end(t0)
            self.verified_len += 1
            return outputs

        t0 = self._profile_clock_start()
        self._rollback_kv_cache(correct_ids_index_path, tree.nodes_per_layer)
        is_having_zero_weight = tree.verified_update(correct_ids_index_path)
        stats["tree_time"] += self._profile_clock_end(t0)

        if is_having_zero_weight is not None:
            self.drafter_forward_time += 1
            parent_id = is_having_zero_weight

            t0 = self._profile_clock_start()
            length = self.verified_len + tree.nodes_per_layer * tree.size
            self._kv_cache_truncate(length)
            input_ids, position_ids, tree_attention_mask, parents = tree.enqueue_using_level2cache(parent_id)
            tree_attention_mask = self.process_tree_mask(tree_attention_mask, self.verified_len)
            stats["tree_time"] += self._profile_clock_end(t0)

            t0 = self._profile_clock_start()
            if self.is_llama:
                outputs = self.model(
                    input_ids=input_ids,
                    tree_attention_mask=tree_attention_mask,
                    past_key_values=self.past_key_values,
                    position_ids=position_ids,
                )
            if self.is_qwen:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=tree_attention_mask,
                    past_key_values=self.past_key_values,
                    position_ids=position_ids.unsqueeze(0),
                    cache_position=position_ids,
                    use_cache=True,
                )
            stats["model_time"] += self._profile_clock_end(t0)
        return outputs




    def _rollback_kv_cache(self,
                           correct_ids_index_path: torch.Tensor,
                           nodes_per_layer: int,
                           is_reject: bool = False) -> None:
        # 这个位置被拒绝之后不一定长度为1
        start = self.verified_len

        tokens_len = correct_ids_index_path.size(0)
        if tokens_len == 0:
            self._kv_cache_truncate(start)
            return
        current_cache_len = int(self.current_length_data[0].item())
        step_indices = torch.arange(tokens_len, device=correct_ids_index_path.device, dtype=torch.long)
        path_indices = start + correct_ids_index_path.to(dtype=torch.long) + step_indices * nodes_per_layer

        compact_shift = nodes_per_layer * tokens_len - tokens_len
        rest_src_start = start + nodes_per_layer * tokens_len
        rest_len = 0
        if not is_reject and rest_src_start < current_cache_len:
            rest_len = current_cache_len - rest_src_start
        new_cache_len = start + tokens_len + rest_len

        for data in self.past_key_values_data_list:
            local_path_indices = path_indices.to(data.device, non_blocking=True)
            # Gather only accepted-path KV to avoid allocating a large "path + tail" temporary tensor.
            selected = data[..., local_path_indices, :]

            if rest_len > 0 and compact_shift > 0:
                dst_start = start + tokens_len
                # Overlap-safe move: copy tail in chunks where chunk_len <= shift.
                chunk_size = compact_shift
                offset = 0
                while offset < rest_len:
                    chunk_len = min(chunk_size, rest_len - offset)
                    src = data[..., rest_src_start + offset:rest_src_start + offset + chunk_len, :]
                    dst = data[..., dst_start + offset:dst_start + offset + chunk_len, :]
                    dst.copy_(src, non_blocking=True)
                    offset += chunk_len

            data[..., start:start + tokens_len, :].copy_(selected, non_blocking=True)

        self.current_length_data.fill_(new_cache_len)
        # 更新 verified_len
        self.verified_len += tokens_len

    def _kv_cache_truncate(self, cache_len: int):
        self.current_length_data.fill_(cache_len)

    # 传入正确的 路径，更新树并 进行 kv-cache的回滚
    # 由目标模型传过来的正确的更新序列
    def _verified_update(self, tree: TreeCache,
                         correct_ids_index_path: torch.Tensor,
                         length: int,
                         outputs) -> torch.Tensor:
        # 规定 在 tensor 第一个位置为标志位
        # 标志位 index[0] > 0:index[0]为验证序列长度
        # 标志位 index[1] != 0 ： 序列被拒绝， 注意，当序列被拒绝不一定长度为1 且该值为 拒绝后的token_id
        # color_print(f"correct_ids_index_path is {correct_ids_index_path}",3)
        flag = int(correct_ids_index_path[1].item())
        # 正确的 token ids  index 序列
        correct_ids_index_path = correct_ids_index_path[2:length + 2]
        # if not hasattr(self, "drafter_profile_list"):
        #     self.drafter_profile_list = list()
        # self.drafter_profile_list.extend(tree.pick_path_for_profile(correct_ids_index_path))
        # if flag != -1:
        #     self.drafter_profile_list.append(flag)
        # color_print(f"drafter verified tokens are {self.tokenizer.decode(self.drafter_profile_list)}",5)

        if flag != -1:
            # 先回滚，然后携带正确 token 正常推理一次，更新树
            self._rollback_kv_cache(correct_ids_index_path, tree.nodes_per_layer, is_reject=True)
            input_id = torch.tensor(flag,dtype=torch.int, device=self.device).unsqueeze(0).unsqueeze(0)
            # color_print(f"被拒绝后进行推理的 tokenid is{input_id}",3)
            if self.is_qwen:
                token_pos = torch.tensor([self.verified_len], dtype=torch.long, device=self.device)
                outputs = self.model(
                    input_ids=input_id,
                    past_key_values=self.past_key_values,
                    position_ids=token_pos.unsqueeze(0),
                    cache_position=token_pos,
                    use_cache=True,
                )
            else:
                outputs = self.model(
                    input_ids=input_id,
                    past_key_values=self.past_key_values,
                )
            self.drafter_forward_time += 1
            # 此时verified_update 在tree会跳过一层layer
            tree.verified_update(correct_ids_index_path, is_reject=True)
            self.verified_len += 1
            return outputs

        # 进行 kv——cache 回滚
        self._rollback_kv_cache(correct_ids_index_path, tree.nodes_per_layer)
        # 更新树
        is_having_zero_weight = tree.verified_update(correct_ids_index_path)
        if is_having_zero_weight is not None:
            self.drafter_forward_time += 1
            parent_id = is_having_zero_weight
            # 1. kv-cache truncated
            length = self.verified_len + tree.nodes_per_layer * tree.size
            self._kv_cache_truncate(length)
            # 2. enqueue using level_2_cache
            # color_print(f"using level_2_cache enqueue, parent id is {parent_id}")
            input_ids, position_ids, tree_attention_mask, parents = tree.enqueue_using_level2cache(parent_id)
            # 3. send message
            # I don't send message I will change the communication method
            # 4. decode once and get output
            tree_attention_mask = self.process_tree_mask(tree_attention_mask, self.verified_len)
            if self.is_llama:
                outputs = self.model(
                    input_ids=input_ids,
                    tree_attention_mask=tree_attention_mask,
                    past_key_values=self.past_key_values,
                    position_ids=position_ids,
                )
            if self.is_qwen:
                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=tree_attention_mask,
                    past_key_values=self.past_key_values,
                    position_ids=position_ids.unsqueeze(0),
                    cache_position=position_ids,
                    use_cache=True,
                )
            # color_print("divergence")
        return outputs
