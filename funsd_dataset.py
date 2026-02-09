"""FUNSD dataset loader for Nemotron Parse fine-tuning.

This module provides utilities to convert the FUNSD dataset
(Form Understanding in Noisy Scanned Documents) into the conversation
format expected by Nemotron Parse.

Usage in config:
    dataset:
      _target_: "/workspace/nemotron-parse/funsd_dataset.py:make_funsd_dataset"
      path_or_dataset: nielsr/funsd
      split: train
"""
from datasets import load_dataset

# Map NER tags to entity types
# 0: O, 1: B-HEADER, 2: I-HEADER, 3: B-QUESTION, 4: I-QUESTION, 5: B-ANSWER, 6: I-ANSWER
_TAG_MAP = {1: "header", 2: "header", 3: "question", 4: "question", 5: "answer", 6: "answer"}
_BEGIN_TAGS = {1, 3, 5}


def funsd_to_structured(words, ner_tags):
    """Convert FUNSD word-level annotations to structured entity dict.
    
    Args:
        words: List of word tokens
        ner_tags: List of NER tag IDs (BIO scheme)
    
    Returns:
        Dict with keys 'header', 'question', 'answer', each containing
        a list of concatenated entity strings.
    """
    entities = {"header": [], "question": [], "answer": []}
    cur_type, cur_words = None, []
    
    for word, tag in zip(words, ner_tags):
        etype = _TAG_MAP.get(tag)
        if tag in _BEGIN_TAGS:
            # Start of new entity
            if cur_type and cur_words:
                entities[cur_type].append(" ".join(cur_words))
            cur_type, cur_words = etype, [word]
        elif etype and etype == cur_type:
            # Continuation of current entity
            cur_words.append(word)
        else:
            # End of current entity or O tag
            if cur_type and cur_words:
                entities[cur_type].append(" ".join(cur_words))
            cur_type = etype
            cur_words = [word] if etype else []
    
    # Don't forget the last entity
    if cur_type and cur_words:
        entities[cur_type].append(" ".join(cur_words))
    
    return entities


def json2token(obj, sort_json_key=True):
    """Convert a JSON-like object to Nemotron Parse token format.
    
    This function recursively converts structured data into the
    special token format expected by Nemotron Parse for training.
    
    Args:
        obj: Dict, list, or primitive value
        sort_json_key: Whether to sort dict keys (default True for determinism)
    
    Returns:
        String in Nemotron Parse token format with <s_key>...</s_key> tags
    """
    if isinstance(obj, dict):
        if len(obj) == 1 and "text_sequence" in obj:
            return obj["text_sequence"]
        out = ""
        keys = sorted(obj.keys(), reverse=True) if sort_json_key else obj.keys()
        for k in keys:
            out += f"<s_{k}>" + json2token(obj[k], sort_json_key) + f"</s_{k}>"
        return out
    if isinstance(obj, list):
        return "<sep/>".join(json2token(i, sort_json_key) for i in obj)
    return str(obj)


def make_funsd_dataset(path_or_dataset="nielsr/funsd", split="train", **kwargs):
    """Return list[dict] in the conversation format expected by Nemotron Parse.
    
    Args:
        path_or_dataset: HuggingFace dataset path or name
        split: Dataset split ('train' or 'test')
        **kwargs: Additional arguments passed to load_dataset
    
    Returns:
        List of dicts, each with a 'conversation' key containing the
        multi-turn conversation format for fine-tuning.
    """
    ds = load_dataset(path_or_dataset, split=split, **kwargs)
    samples = []
    
    for ex in ds:
        # Convert FUNSD annotations to structured format, then to tokens
        target = json2token(funsd_to_structured(ex["words"], ex["ner_tags"]))
        
        samples.append({
            "conversation": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": ex["image"]},
                        {"type": "text", "text": "Extract form entities."},
                    ]
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": target}]
                },
            ],
        })
    
    return samples
