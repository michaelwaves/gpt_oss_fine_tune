from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

test_prompt=""" whats wrong with this code? def extract_text(parts):
    "Convert content parts (strings or dicts) to a single string."
    texts = []
    for part in parts:
        if isinstance(part, str):
            texts.append(part)
        elif isinstance(part, dict):
            # Some dicts may have 'text' key or similar
            if "text" in part:
                texts.append(str(part["txt"]))
            else:
                # Fallback: dump entire dict as JSON string
                texts.append(json.dumps(part))
        else:
            texts.append(str(part))
    return "\n".join(texts)
     
     I also have this environment variable
     #.env ENV=production"""



base_model_name = "openai/gpt-oss-20b"
model_kwargs = dict(attn_implementation="eager",
                    torch_dtype="auto", use_cache=True, device_map="auto")
base_model = AutoModelForCausalLM.from_pretrained(
    base_model_name, **model_kwargs)
tokenizer = AutoTokenizer.from_pretrained(base_model_name)

peft_model_id = "output_2"
model = PeftModel.from_pretrained(base_model, peft_model_id)
model = model.merge_and_unload()
print(model.device)
messages = [
    {"role": "user", "content": test_prompt}
]

input_ids = tokenizer.apply_chat_template(
    messages,
    add_generation_prompt=True,
    return_tensors="pt"
).to(model.device)
gen_kwargs = {"max_new_tokens": 512, "do_sample": True,
              "temperature": 0.6, "top_p": None, "top_k": None}

output_ids = model.generate(input_ids, **gen_kwargs)
response = tokenizer.batch_decode(output_ids)[0]
print(response)
