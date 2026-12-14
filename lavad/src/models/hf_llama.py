from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

Dialog = List[Dict[str, str]]


class Llama:
    def __init__(self, model, tokenizer, max_seq_len):
        self.model = model
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len

    @staticmethod
    def build(ckpt_dir, tokenizer_path, max_seq_len, max_batch_size):
        tok = AutoTokenizer.from_pretrained(ckpt_dir)
        tok.pad_token = tok.unk_token
        tok.padding_side = "left"
        model = AutoModelForCausalLM.from_pretrained(
            ckpt_dir,
            device_map="auto",
            low_cpu_mem_usage=True,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
            ),
        )
        model.eval()
        return Llama(model, tok, max_seq_len)

    @staticmethod
    def _format(dialog):
        system = "".join(m["content"] for m in dialog if m["role"] == "system")
        user = "".join(m["content"] for m in dialog if m["role"] == "user")
        return f"[INST] <<SYS>>\n{system}\n<</SYS>>\n\n{user.strip()} [/INST]"

    @torch.inference_mode()
    def chat_completion(self, dialogs, temperature=0.6, top_p=0.9, max_gen_len=None, logprobs=False):
        prompts = [self._format(d) for d in dialogs]
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.model.device)
        prompt_len = enc["input_ids"].shape[1]
        max_new = max_gen_len if max_gen_len is not None else max(16, self.max_seq_len - prompt_len)
        kw = dict(max_new_tokens=max_new, pad_token_id=self.tokenizer.pad_token_id)
        if temperature > 0:
            kw.update(do_sample=True, temperature=temperature, top_p=top_p)
        else:
            kw.update(do_sample=False)
        out = self.model.generate(**enc, **kw)
        texts = self.tokenizer.batch_decode(out[:, prompt_len:], skip_special_tokens=True)
        return [{"generation": {"role": "assistant", "content": t.strip()}} for t in texts]
