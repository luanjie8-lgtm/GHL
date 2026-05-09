#!/usr/bin/env python3
import json
import time
from flask import Flask, request, jsonify
import torch

app = Flask(__name__)

# Globals
model = None
tokenizer = None

def load_model():
    """Load Yi-1.5-9B-Chat model."""
    global model, tokenizer

    model_path = "/root/autodl-fs/Yi-1.5-9B-Chat"
    print(f"Loading model: {model_path}")

    try:
        # Try loading tokenizer
        from transformers import AutoTokenizer

        # Try default settings first
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                trust_remote_code=True,
                local_files_only=True
            )
            print("Tokenizer loaded with default settings")
        except Exception as e:
            print(f"Default tokenizer load failed: {e}")
            # Try slow tokenizer
            try:
                tokenizer = AutoTokenizer.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    use_fast=False,
                    local_files_only=True
                )
                print("Slow tokenizer loaded successfully")
            except Exception as e2:
                print(f"Slow tokenizer also failed: {e2}")
                # Fallback to GPT2Tokenizer
                from transformers import GPT2Tokenizer
                tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
                tokenizer.pad_token = tokenizer.eos_token
                print("Using GPT2Tokenizer as fallback")

        # Prefer low VRAM: 4-bit quantization or device_map=auto
        from transformers import AutoModelForCausalLM
        use_cuda = torch.cuda.is_available()
        model = None

        try:
            # 4-bit if bitsandbytes is available
            from transformers import BitsAndBytesConfig
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                trust_remote_code=True,
                quantization_config=bnb_config,
                device_map="auto",
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
            print("Loaded model with 4-bit quantization + device_map=auto")
        except Exception as e_bnb:
            print(f"4-bit quantization unavailable or failed: {e_bnb}")
            # Fallback to device_map=auto (half precision)
            try:
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    torch_dtype=torch.float16 if use_cuda else torch.float32,
                    device_map="auto" if use_cuda else None,
                    low_cpu_mem_usage=True,
                    local_files_only=True,
                )
                print("Loaded model with device_map=auto")
            except Exception as e_auto:
                print(f"device_map=auto failed: {e_auto}")
                # Final fallback to CPU
                model = AutoModelForCausalLM.from_pretrained(
                    model_path,
                    trust_remote_code=True,
                    torch_dtype=torch.float32,
                    local_files_only=True,
                )
                model = model.to("cpu")
                print("Insufficient VRAM; running on CPU")

        print("Model loaded.")

    except Exception as e:
        print(f"Model load failed: {e}")
        print("Ensure required packages: pip install transformers>=4.37.0 accelerate bitsandbytes")
        raise e

@app.route('/v1/yi/chat/completions', methods=['POST'])
def yi_chat_completions():
    """Yi-specific chat endpoint."""
    try:
        data = request.json
        messages = data.get('messages', [])
        max_tokens = data.get('max_tokens', 128)
        temperature = data.get('temperature', 0.7)

        # Use chat template when available
        try:
            prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        except Exception:
            # Fallback to simple concatenation
            prompt = ""
            for msg in messages:
                role = msg.get('role', 'user')
                content = msg.get('content', '')
                if role == 'user':
                    prompt += f"<|im_start|>user\n{content}<|im_end|>\n"
                elif role == 'assistant':
                    prompt += f"<|im_start|>assistant\n{content}<|im_end|>\n"
            prompt += "<|im_start|>assistant\n"

        # Generate response
        device = next(model.parameters()).device
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )

        response_text = tokenizer.decode(outputs[0][inputs['input_ids'].shape[1]:], skip_special_tokens=True)

        return jsonify({
            "id": f"chatcmpl-{int(time.time())}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": "yi-1.5-9b-chat",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": response_text
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": int(inputs['input_ids'].shape[1]),
                "completion_tokens": int(len(outputs[0]) - inputs['input_ids'].shape[1]),
                "total_tokens": int(len(outputs[0]))
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check."""
    return jsonify({"status": "healthy", "model_loaded": model is not None})

if __name__ == '__main__':
    print("Starting Yi-1.5-9B-Chat server...")
    load_model()
    print("Starting Flask server on port 8005")
    app.run(host='0.0.0.0', port=8005, debug=False)



