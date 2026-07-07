import time

import torch

from drafter_decoding.DecodingModel import DecodingModel
from util import *


class ParallelDecodingModel(DecodingModel):
    def __init__(self, parser_args):
        super().__init__(None, None, None, parser_args=parser_args)
        self.nodes_per_layer: int = parser_args.nodes_per_layer
        self.max_depth: int = parser_args.max_depth

    def _build_eval_input_ids(self):
        encode_special_token_flag = not (
            "Llama-3.2-1B-Instruct" in self.parser_args.draft_models_dir
            and "Llama-3.1-8B-Instruct" in self.parser_args.target_model
        )
        is_qwen3 = "qwen3" in self.parser_args.target_model_dir.lower()
        prompt = (
            "A man lives on the 10th floor. He takes the elevator down to the 1st floor every morning. When returning, he only goes up to the 7th floor and walks the rest, except on rainy days. Explain the logical reason."
        )

        if is_qwen3 and hasattr(self.tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]

            try:
                # Qwen3 official usage: render chat template first, then tokenize.
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=bool(self.enable_thinking),
                )
            except TypeError:
                text = self.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                if self.enable_thinking is False:
                    print("Warning: current transformers/tokenizer does not support `enable_thinking`; fallback may still produce thinking output.")

            encoded = self.tokenizer(
                text,
                return_tensors="pt",
                add_special_tokens=False,
            )
            return encoded.input_ids.to(self.device)

        input_ids = self.tokenizer.encode(
            prompt,
            add_special_tokens=encode_special_token_flag,
        )
        return torch.tensor(input_ids).unsqueeze(0).to(self.device)

    def eval(self):
        input_ids = self._build_eval_input_ids()

        if self.parser_args.eval_mode == "two_model":
            if getattr(self.parser_args, "profile_system_overhead", False):
                print("Running dedicated two-model overhead profiling chain on a single prompt.")
                self.run_two_model_decode(input_ids, self.nodes_per_layer, self.max_depth)
            else:
                if self.is_target_model:
                    self.decoding_with_cache_sycn(input_ids, self.nodes_per_layer, self.max_depth)
                if self.is_drafter:
                    self.draft(input_ids, self.nodes_per_layer, self.max_depth)
        elif self.parser_args.eval_mode == "single_model":
            start_time = time.time()
            generate_ids = self.autoregressive_decoding(input_ids)
            end_time = time.time()
            new_tokens = generate_ids.shape[1] - input_ids.shape[1]
            print(f" time is {end_time - start_time}, tokens/s is {new_tokens / (end_time - start_time)}")
        elif self.parser_args.eval_mode == "speculative":
            start_time = time.time()
            generate_ids = self.standard_speculative_decoding(input_ids)
            end_time = time.time()
            new_tokens = generate_ids.shape[1] - input_ids.shape[1]
            print(f" time is {end_time - start_time}, tokens/s is {new_tokens / (end_time - start_time)}")


if __name__ == '__main__':
    parser_args = parse_arguments()
    print(parser_args)
    model = ParallelDecodingModel(parser_args)
    model.eval()
