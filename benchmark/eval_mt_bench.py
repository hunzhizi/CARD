import os
import sys

from drafter_decoding.Config import Config

sys.path.append(os.path.join(sys.path[0], "../"))
import torch
import json
import tqdm
import time
import random
from drafter_decoding.util import seed_everything, parse_arguments
from drafter_decoding.DecodingModel import DecodingModel
import torch.distributed as dist
from fastchat.model import get_conversation_template
import shortuuid



def read_results(file_path):
    f = open(file_path)
    data = [json.loads(line) for line in f.readlines()]
    record = {}
    for item in data:
        if item["category"] not in record:
            record[item["category"]] = {"wall_time": [], "num_token": []}
        for choice in item["choices"]:
            record[item["category"]]["wall_time"].extend(choice["wall_time"])
            record[item["category"]]["num_token"].extend(choice["num_token"])
    return record


class EvalMTBench(DecodingModel):
    def __init__(self, parser_args):
        super().__init__(None, None, None, parser_args=parser_args)
        self.nodes_per_layer: int = parser_args.nodes_per_layer
        self.max_depth: int = parser_args.max_depth
        self.dataset_name = "MT-bench"
        # load relative resources
        self.load_data()
        self.seed_set = set()

        self.model_id = "llama-3.1"
        target_model_dir_lower = self.parser_args.target_model_dir.lower()
        if "qwen3" in target_model_dir_lower:
            self.model_id = "qwen3"
        elif "llama-2" in target_model_dir_lower:
            self.model_id = "llama-2-chat"
        elif "llama-3" in target_model_dir_lower:
            self.model_id = "llama-3"
        # elif "vicuna" in self.parser_args.draft_model and "vicuna" in self.parser_args.target_model:
        #     self.model_id = "vicuna"
        # elif "Llama-3.1" in self.parser_args.draft_model and "Llama-3.1" in self.parser_args.target_model:
        #     self.model_id = "llama-3.1"
        # else:
        #     raise NotImplementedError

    def load_data(self):
        # * load evaluation data
        self.color_print(f"Loading MT-bench data...", 3)
        data = []
        with open(os.path.join(self.parser_args.data_path, "mt_bench.jsonl")) as f:
            for line in f.readlines():
                datum = json.loads(line)
                data.append(datum)
        self.data = data[:200]

    def preprocess(self, input_text):
        pass

    def postprocess(self, input_text, output_text):
        pass

    def _build_chat_input_ids(self, messages, question_text):
        messages.append({
            "role": "user",
            "content": question_text
        })
        if self.model_id == "qwen3":
            try:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(self.enable_thinking),
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if self.enable_thinking is False:
                    print("Warning: current tokenizer does not support `enable_thinking`; output may still contain thinking blocks.")
        else:
            prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

    def _clean_output_text(self, output_text: str) -> str:
        for special_token in self.tokenizer.special_tokens_map.values():
            if isinstance(special_token, list):
                for special_tok in special_token:
                    if isinstance(special_tok, str) and len(special_tok) > 0:
                        output_text = output_text.replace(special_tok, "")
            elif isinstance(special_token, str) and len(special_token) > 0:
                output_text = output_text.replace(special_token, "")
        return output_text.strip()

    def _compact_inference_metrics(self, inference_view):
        if not inference_view:
            return {}
        fields = ("mean_acc_len", "forward_time", "reject_len_list", "acc_len_list")
        return {field: inference_view.get(field) for field in fields if field in inference_view}

    @torch.no_grad()
    def eval(self):
        out_path = os.path.join(self.parser_args.exp_name, f"{self.parser_args.eval_mode}_mt_bench.jsonl")
        out_f = open(out_path, "a")

        for question in tqdm.tqdm(self.data, total=len(self.data), disable=not self.is_target_model, ncols=50):

            choices = []
            # set random seed. Ensure each experiment runs with a unique random seed.
            for i in range(self.parser_args.num_samples_per_task):
                while self.seed in self.seed_set:
                    self.seed = random.randint(0, 1000000)
                seed_everything(self.seed)

                messages = None
                conv = None
                use_tokenizer_chat_template = (
                    self.model_id in ("llama-3", "llama-2-chat", "qwen3")
                    and hasattr(self.tokenizer, "apply_chat_template")
                )
                if use_tokenizer_chat_template and self.model_id in ("llama-3", "llama-2-chat"):
                    messages = [
                        {"role": "system",
                         "content": "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."},
                    ]
                elif use_tokenizer_chat_template and self.model_id == "qwen3":
                    messages = []
                else:
                    conv = get_conversation_template(self.model_id)
                    if self.model_id == "llama-2-chat":
                        sys_p = "You are a helpful, respectful and honest assistant. Always answer as helpfully as possible, while being safe.  Your answers should not include any harmful, unethical, racist, sexist, toxic, dangerous, or illegal content. Please ensure that your responses are socially unbiased and positive in nature.\n\nIf a question does not make any sense, or is not factually coherent, explain why instead of answering something not correct. If you don't know the answer to a question, please don't share false information."
                        conv.system_message = sys_p

                turns = []
                wall_time = []
                num_token = []
                inference_metrics = []
                for turn_idx in range(len(question["turns"])):
                    qs = question["turns"][turn_idx]

                    if use_tokenizer_chat_template:
                        input_ids = self._build_chat_input_ids(messages, qs)
                    else:
                        conv.append_message(conv.roles[0], qs)
                        conv.append_message(conv.roles[1], None)
                        prompt = conv.get_prompt() + " "
                        input_ids = torch.tensor(self.tokenizer.encode(prompt)).unsqueeze(0).to(self.device)
                    torch.cuda.synchronize()
                    inference_view = None
                    if self.parser_args.eval_mode == "two_model":
                        if self.is_target_model:
                            start_time = time.time()
                            output_ids = self.decoding_with_cache_sycn(
                                input_ids,
                                self.nodes_per_layer,
                                self.max_depth,
                            )
                            end_time = time.time()
                            inference_view = self.inference_data.get_inference_data(is_store=False, is_reset=True)
                        if self.is_drafter:
                            self.draft(input_ids, self.nodes_per_layer, self.max_depth)
                    elif self.parser_args.eval_mode in ("single_model", "speculative"):
                        start_time = time.time()
                        if self.parser_args.eval_mode == "speculative":
                            output_ids = self.standard_speculative_decoding(input_ids)
                            inference_view = self.inference_data.get_inference_data(is_store=False, is_reset=True)
                        else:
                            output_ids = self.autoregressive_decoding(input_ids)
                        end_time = time.time()
                    torch.cuda.synchronize()
                    dist.barrier()
                    output_text = None
                    if self.is_target_model:
                        output_text = self.tokenizer.decode(
                            output_ids[0, input_ids.shape[1]:],
                            skip_special_tokens=False,
                            clean_up_tokenization_spaces=False,
                        )
                        output_text = self._clean_output_text(output_text)

                    # Keep multi-turn dialog state identical on drafter/target.
                    if self.parser_args.eval_mode == "two_model":
                        synced_text = [output_text]
                        dist.broadcast_object_list(synced_text, src=Config.TARGET_MODEL_RANK)
                        output_text = synced_text[0]

                    if use_tokenizer_chat_template:
                        messages.append({
                            "role": "assistant",
                            "content": output_text
                        })
                    else:
                        conv.messages[-1][-1] = output_text

                    if self.is_target_model:
                        turns.append(output_text)
                        wall_time.append(end_time - start_time)
                        num_token.append(output_ids.shape[1] - input_ids.shape[1])
                        inference_metrics.append(self._compact_inference_metrics(inference_view))
                choices.append({
                    "index": i,
                    "wall_time": wall_time,
                    "num_token": num_token,
                    "turns": turns,
                    "inference_metrics": inference_metrics,
                })

            ans_json = {
                "question_id": question["question_id"],
                "category": question["category"],
                "answer_id": shortuuid.uuid(),
                "model_id": self.model_id,
                "choices": choices,
                "tstamp": time.time(),
            }
            if self.is_target_model:
                out_f.write(json.dumps(ans_json, ensure_ascii=False) + "\n")
                out_f.flush()
        out_f.close()

        self.color_print(f"current eval mode: {self.parser_args.eval_mode}", 0)

        record = read_results(out_path)

        total_num_token, total_wall_time = [], []

        for k in record:
            if k == "writing":
                num_tokens = torch.tensor(record[k]["num_token"][1:])
                wall_times = torch.tensor(record[k]["wall_time"][1:])
                total_num_token.extend(record[k]["num_token"][1:])
                total_wall_time.extend(record[k]["wall_time"][1:])
            else:
                num_tokens = torch.tensor(record[k]["num_token"])
                wall_times = torch.tensor(record[k]["wall_time"])
                total_num_token.extend(record[k]["num_token"])
                total_wall_time.extend(record[k]["wall_time"])

            speed = num_tokens / wall_times
            self.color_print(
                f"Generating speed of category {k}: {speed.float().mean().item():.2f} with std {speed.float().std().item()} token / second",
                2)

        total_speed = torch.tensor(total_num_token) / torch.tensor(total_wall_time)
        self.color_print(
            f"Average generating speed: {total_speed.float().mean().item()} with std {total_speed.float().std().item()} token / second",
            2)

if __name__ == "__main__":
    parser_args = parse_arguments()
    alg = EvalMTBench(parser_args)
    alg.eval()
