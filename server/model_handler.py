from transformers import AutoTokenizer, AutoModelForCausalLM
import torch
import os

# Dictionary to cache loaded models
MODELS = {}
TOKENIZERS = {}

MODEL_NAMES = {
    "GPT-Medium": "EleutherAI/gpt-neo-1.3B",
    "GPT-Neo 125M": "EleutherAI/gpt-neo-125M",
    "BLOOM-560M": "bigscience/bloom-560m"
}

def load_model(model_name):
    if model_name not in MODELS:
        print(f"Loading {model_name}...")
        tokenizer = AutoTokenizer.from_pretrained(MODEL_NAMES[model_name])
        model = AutoModelForCausalLM.from_pretrained(MODEL_NAMES[model_name])
        tokenizer.pad_token = tokenizer.eos_token
        MODELS[model_name] = model
        TOKENIZERS[model_name] = tokenizer
    return MODELS[model_name], TOKENIZERS[model_name]


def is_partial_word(text):
    # Returns True if the last character is not whitespace (user is typing a word)
    return len(text) > 0 and not text[-1].isspace()

def predict_next_words(text, model_name="GPT-Neo 125M", max_words=5, num_completions=5):
    """
    Use LLM for both word completion and next-word prediction.
    If user is typing a word (partial), prompt LLM to complete the word fragment.
    If user just finished a word, prompt LLM to predict the next word.
    """
    model, tokenizer = load_model(model_name)
    inputs = tokenizer(text, return_tensors="pt")
    suggestions = set()
    FAST_TOKENS = 2
    FAST_RETURNS = 2
    if is_partial_word(text):
        # User is typing a word, ask LLM to complete the word
        outputs = model.generate(
            **inputs,
            max_new_tokens=FAST_TOKENS,  # Fewer tokens for speed
            do_sample=True,
            top_k=40,
            top_p=0.92,
            num_return_sequences=FAST_RETURNS,
            pad_token_id=tokenizer.eos_token_id
        )
        last_word = text.split()[-1] if text.split() else ""
        for output in outputs:
            generated_text = tokenizer.decode(output, skip_special_tokens=True)
            new_part = generated_text[len(text):].strip()
            # Try to extract valid completions
            if new_part:
                # If the output starts with the last word, take the next token/fragment
                if new_part.startswith(last_word) and new_part != last_word:
                    completion = new_part[len(last_word):].split()[0] if len(new_part) > len(last_word) else ""
                    if completion and completion.isalpha() and len(completion) > 1:
                        suggestions.add(last_word + completion)
                # Otherwise, extract all valid word completions from the output
                for word in new_part.split():
                    if word.isalpha() and len(word) > 1:
                        suggestions.add(word)
            if len(suggestions) >= max_words:
                break
        # Fallback: if no suggestions, add the raw LLM output
        if not suggestions and outputs is not None and len(outputs) > 0:
            for output in outputs:
                generated_text = tokenizer.decode(output, skip_special_tokens=True)
                new_part = generated_text[len(text):].strip()
                if new_part:
                    suggestions.add(new_part)
                if len(suggestions) >= max_words:
                    break
    else:
        # User finished a word, ask LLM for next word(s)
        outputs = model.generate(
            **inputs,
            max_new_tokens=FAST_TOKENS,  # Fewer tokens for speed
            do_sample=True,
            top_k=40,
            top_p=0.92,
            num_return_sequences=FAST_RETURNS,
            pad_token_id=tokenizer.eos_token_id
        )
        for output in outputs:
            generated_text = tokenizer.decode(output, skip_special_tokens=True)
            new_part = generated_text[len(text):].strip()
            # Extract all valid next words from the output
            for word in new_part.split():
                if word.isalpha() and len(word) > 1:
                    suggestions.add(word)
                if len(suggestions) >= max_words:
                    break
            if len(suggestions) >= max_words:
                break
        # Fallback: if no suggestions, add the raw LLM output
        if not suggestions and outputs is not None and len(outputs) > 0:
            for output in outputs:
                generated_text = tokenizer.decode(output, skip_special_tokens=True)
                new_part = generated_text[len(text):].strip()
                if new_part:
                    suggestions.add(new_part)
                if len(suggestions) >= max_words:
                    break
    # Always return a list, even if empty
    return list(sorted(suggestions))
