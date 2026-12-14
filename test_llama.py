import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

p = "/home/ccondori/Anomalia/llama/Llama-2-13b-chat-hf"
tok = AutoTokenizer.from_pretrained(p)
m = AutoModelForCausalLM.from_pretrained(
    p,
    device_map="auto",
    low_cpu_mem_usage=True,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16,
    ),
)
x = tok("Describe una escena de pelea en una frase.", return_tensors="pt").to("cuda")
out = m.generate(**x, max_new_tokens=40)
print(tok.decode(out[0], skip_special_tokens=True))
print("VRAM maxima:", round(torch.cuda.max_memory_allocated() / 1e9, 1), "GB")
