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

def is_relevant_word(word, context_text):
    """Check if a word is relevant to the given context"""
    if not context_text:
        return True
    
    # Common relevant words that are always good
    always_relevant = {"the", "and", "or", "but", "with", "for", "to", "of", "in", "on", "at", "by", "from", "as", "is", "are", "was", "were", "be", "been", "have", "has", "had", "do", "does", "did", "will", "would", "can", "could", "should", "may", "might", "must"}
    
    if word.lower() in always_relevant:
        return True
    
    # Check if word appears in context (good relevance)
    if word.lower() in context_text.lower():
        return True
    
    # Check for semantic similarity (simple word relationships)
    context_words = context_text.lower().split()
    
    # Weather-related words
    weather_words = {"sunny", "rainy", "cloudy", "cold", "hot", "warm", "cool", "windy", "snow", "rain", "weather"}
    if any(w in weather_words for w in context_words) and word.lower() in weather_words:
        return True
    
    # Time-related words
    time_words = {"morning", "afternoon", "evening", "night", "today", "tomorrow", "yesterday", "week", "month", "year", "time", "hour", "minute"}
    if any(w in time_words for w in context_words) and word.lower() in time_words:
        return True
    
    # Action words
    action_words = {"go", "come", "see", "look", "hear", "feel", "think", "know", "want", "need", "like", "love", "help", "make", "take", "give", "get", "put", "find", "work", "play", "eat", "drink", "sleep", "walk", "run", "talk", "read", "write"}
    if any(w in action_words for w in context_words) and word.lower() in action_words:
        return True
    
    # Default to True for now (can be made more sophisticated)
    return True

def is_relevant_phrase(phrase, context_text):
    """Check if a phrase is relevant to the given context"""
    if not context_text:
        return True
    
    phrase_words = phrase.lower().split()
    context_words = context_text.lower().split()
    
    # Check if any phrase word appears in context
    for phrase_word in phrase_words:
        if phrase_word in context_words:
            return True
    
    # Check for common relevant phrase patterns
    relevant_patterns = [
        "is good", "is bad", "is nice", "is great", "is beautiful", "is wonderful",
        "thank you", "you're welcome", "how are", "what is", "where is", "when is",
        "i want", "i need", "i have", "i am", "i will", "i can", "i should"
    ]
    
    phrase_lower = phrase.lower()
    for pattern in relevant_patterns:
        if pattern in phrase_lower:
            return True
    
    return True

def get_context_prompt(text, is_partial_word, last_word=""):
    """Generate better prompts based on context for improved relevance and accuracy"""
    if is_partial_word:
        # For partial words, create a completion-focused prompt with context
        if len(last_word) >= 3:
            # Get context from previous words
            context_words = text.split()[:-1]
            context = " ".join(context_words[-3:]) if context_words else ""
            if context:
                return f"In the context '{context}', what word completes '{last_word}'? {text}"
            else:
                return f"What English word completes '{last_word}'? {text}"
        else:
            return f"What English word starts with '{last_word}'? {text}"
    else:
        # For complete sentences, create a continuation-focused prompt with better context
        text_lower = text.lower().strip()
        
        # Add specific context hints for better suggestions
        if text_lower.endswith("the weather is"):
            return f"Complete this sentence about weather: {text}"
        elif text_lower.endswith("i want to"):
            return f"Complete this sentence about what you want to do: {text}"
        elif text_lower.endswith("thank you"):
            return f"Complete this thank you expression: {text}"
        elif text_lower.endswith("how are"):
            return f"Complete this question about how someone is: {text}"
        elif text_lower.endswith("what is"):
            return f"Complete this question asking what something is: {text}"
        elif text_lower.endswith("where is"):
            return f"Complete this question asking where something is: {text}"
        elif text_lower.endswith("when is"):
            return f"Complete this question asking when something is: {text}"
        elif text_lower.endswith("why is"):
            return f"Complete this question asking why something is: {text}"
        else:
            return f"Continue this English sentence naturally: {text}"

def is_english_text(text):
    """Check if text contains only English characters and common punctuation"""
    if not text:
        return False
    
    # Allow English letters, numbers, spaces, and common punctuation
    allowed_chars = set('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?;:\'"()-')
    
    # Check if all characters are allowed
    for char in text:
        if char not in allowed_chars:
            return False
    
    # Additional check: ensure it's not just numbers or special characters
    alpha_chars = sum(1 for c in text if c.isalpha())
    if alpha_chars == 0:
        return False
    
    return True

def clean_suggestion(suggestion, original_text="", is_partial_word=False, last_word=""):
    """Clean and validate suggestions for better accuracy - English only"""
    if not suggestion:
        return None
    
    # Remove extra whitespace and clean up
    suggestion = suggestion.strip()
    
    # Filter out non-English suggestions
    if not is_english_text(suggestion):
        return None
    
    # If it's a partial word completion
    if is_partial_word and last_word:
        # Check if suggestion starts with the partial word
        if suggestion.lower().startswith(last_word.lower()):
            # Extract just the completion part
            completion = suggestion[len(last_word):].strip()
            if completion and completion.isalpha() and is_english_text(completion):
                return last_word + completion
    
    # Remove common punctuation that shouldn't be in suggestions
    suggestion = suggestion.replace('"', '').replace("'", '').replace('`', '')
    
    # Split by common delimiters and take the first meaningful part
    for delimiter in ['.', ',', '!', '?', ';', ':', '\n', '\t']:
        if delimiter in suggestion:
            suggestion = suggestion.split(delimiter)[0].strip()
            break
    
    # Ensure it's not too long (max 3 words for single suggestions)
    words = suggestion.split()
    if len(words) > 3:
        suggestion = ' '.join(words[:3])
    
    # Final English validation
    if not is_english_text(suggestion):
        return None
    
    # Basic validation
    if len(suggestion) < 2:
        return None
    
    return suggestion

def predict_next_words(text, model_name="GPT-Neo 125M", max_words=5, num_completions=8):
    """
    Enhanced LLM prediction with better accuracy and support for:
    - Complete word completion for partial words
    - Next word prediction
    - Complete phrase/line suggestions
    """
    if not text.strip():
        return []
    
    model, tokenizer = load_model(model_name)
    is_partial = is_partial_word(text)
    last_word = text.split()[-1] if text.split() and is_partial else ""
    
    # Generate better prompts for improved accuracy
    enhanced_prompt = get_context_prompt(text, is_partial, last_word)
    
    # Tokenize with the enhanced prompt
    inputs = tokenizer(enhanced_prompt, return_tensors="pt", truncation=True, max_length=512)
    
    suggestions = set()
    word_completions = set()
    phrase_suggestions = set()
    
    # Generate multiple variations for better relevance and accuracy
    generation_configs = [
        # Configuration 1: High relevance for context-aware suggestions
        {
            "max_new_tokens": 15,
            "do_sample": True,
            "top_k": 30,
            "top_p": 0.9,
            "temperature": 0.3,
            "num_return_sequences": 8,
            "pad_token_id": tokenizer.eos_token_id,
            "repetition_penalty": 1.2,
            "no_repeat_ngram_size": 2
        },
        # Configuration 2: Balanced relevance and creativity
        {
            "max_new_tokens": 12,
            "do_sample": True,
            "top_k": 25,
            "top_p": 0.85,
            "temperature": 0.25,
            "num_return_sequences": 6,
            "pad_token_id": tokenizer.eos_token_id,
            "repetition_penalty": 1.3,
            "no_repeat_ngram_size": 3
        },
        # Configuration 3: Conservative high-quality relevant suggestions
        {
            "max_new_tokens": 8,
            "do_sample": True,
            "top_k": 20,
            "top_p": 0.8,
            "temperature": 0.2,
            "num_return_sequences": 4,
            "pad_token_id": tokenizer.eos_token_id,
            "repetition_penalty": 1.4,
            "no_repeat_ngram_size": 4
        }
    ]
    
    for config in generation_configs:
        try:
            outputs = model.generate(**inputs, **config)
            
            for output in outputs:
                generated_text = tokenizer.decode(output, skip_special_tokens=True)
                
                # Remove the original prompt to get just the new content
                if enhanced_prompt in generated_text:
                    new_content = generated_text[len(enhanced_prompt):].strip()
                else:
                    new_content = generated_text[len(text):].strip()
                
                if not new_content:
                    continue
                
                # Process different types of suggestions
                if is_partial and last_word:
                    # Word completion suggestions
                    cleaned = clean_suggestion(new_content, text, True, last_word)
                    if cleaned:
                        word_completions.add(cleaned)
                
                # Phrase/line suggestions (longer completions)
                if len(new_content.split()) >= 2:
                    phrase_cleaned = clean_suggestion(new_content, text)
                    if phrase_cleaned and len(phrase_cleaned) > len(text.split()[-1]) if text.split() else True:
                        phrase_suggestions.add(phrase_cleaned)
                
                # Individual word suggestions - English only
                words = new_content.split()
                for word in words:
                    word_cleaned = clean_suggestion(word, text)
                    if word_cleaned and is_english_text(word_cleaned):
                        # Additional check: ensure it's a proper English word
                        if len(word_cleaned) >= 2 and word_cleaned.isalpha():
                            suggestions.add(word_cleaned)
                
        except Exception as e:
            print(f"Generation error: {e}")
            continue
    
    # Combine and prioritize suggestions with relevance filtering
    final_suggestions = []
    
    # Priority 1: Word completions (for partial words) - filter by relevance and quality
    if is_partial and word_completions:
        quality_completions = [w for w in word_completions if len(w) >= 3 and w.isalpha() and is_relevant_word(w, text)]
        final_suggestions.extend(quality_completions[:2])
    
    # Priority 2: Phrase suggestions (complete lines) - filter by relevance
    if phrase_suggestions:
        quality_phrases = [p for p in phrase_suggestions if len(p.split()) >= 2 and len(p.split()) <= 5 and is_relevant_phrase(p, text)]
        final_suggestions.extend(quality_phrases[:2])
    
    # Priority 3: Individual word suggestions - filter by relevance and quality
    word_suggestions = [s for s in suggestions if s not in final_suggestions and len(s) >= 3 and s.isalpha() and is_relevant_word(s, text)]
    final_suggestions.extend(word_suggestions[:max_words])
    
    # Remove duplicates while preserving order and ensure English only
    seen = set()
    unique_suggestions = []
    for suggestion in final_suggestions:
        if (suggestion and 
            suggestion not in seen and 
            len(suggestion.strip()) > 0 and
            is_english_text(suggestion.strip())):
            seen.add(suggestion)
            unique_suggestions.append(suggestion.strip())
    
    # Limit to max_words
    return unique_suggestions[:max_words]
    