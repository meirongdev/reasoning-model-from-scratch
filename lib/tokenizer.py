"""Qwen3 tokenizer: the Hugging Face `tokenizers` BPE plus the chat template and special tokens.

Written for this repo (no import of the official package). Same encoding rules as the book's
`Qwen3Tokenizer`; `python -m lib.check_lib` compares the two on a set of strings.
"""

import re
from pathlib import Path

from tokenizers import Tokenizer

SPECIALS = [
    "<|endoftext|>", "<|im_start|>", "<|im_end|>",
    "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
    "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
    "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
]
SPLIT_SPECIALS = re.compile(r"(<\|[^>]+?\|>)")

THINK_TOKEN_ID = 151667      # <think>
END_THINK_TOKEN_ID = 151668  # </think>


class Qwen3Tokenizer:
    """
    apply_chat_template: wrap every prompt as a user turn, "<|im_start|>user\\n...<|im_end|>\\n"
    add_generation_prompt: then open the assistant turn, "<|im_start|>assistant\\n"
    add_thinking: True leaves the model to start its own <think>; False pre-fills an empty think block
    eos_token: "<|endoftext|>" for the base model, "<|im_end|>" for the chat/reasoning model
    """

    def __init__(self, tokenizer_file, eos_token="<|endoftext|>", apply_chat_template=False,
                 add_generation_prompt=False, add_thinking=False):
        tokenizer_file = Path(tokenizer_file)
        if not tokenizer_file.is_file():
            raise FileNotFoundError(tokenizer_file)
        self._tok = Tokenizer.from_file(str(tokenizer_file))
        self.special_to_id = {t: self._tok.token_to_id(t) for t in SPECIALS}
        self.apply_chat_template = apply_chat_template
        self.add_generation_prompt = add_generation_prompt
        self.add_thinking = add_thinking
        self.eos_token = eos_token
        self.eos_token_id = self.special_to_id[eos_token]

    def encode(self, text, chat_wrapped=None):
        """Text -> token ids. Special-token strings in the text map to their ids. `chat_wrapped` overrides
        apply_chat_template for this call (False when encoding an answer that is not a user turn)."""
        if chat_wrapped is None:
            chat_wrapped = self.apply_chat_template
        stripped = text.strip()
        if stripped in self.special_to_id and "\n" not in stripped:  # the text is just one special token
            return [self.special_to_id[stripped]]
        if chat_wrapped:
            text = self._wrap_chat(text)
        ids = []
        for part in filter(None, SPLIT_SPECIALS.split(text)):
            if part in self.special_to_id:
                ids.append(self.special_to_id[part])
            else:
                ids.extend(self._tok.encode(part).ids)
        return ids

    def decode(self, token_ids):
        return self._tok.decode(token_ids, skip_special_tokens=False)

    def _wrap_chat(self, user_msg):
        text = f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        if self.add_generation_prompt:
            text += "<|im_start|>assistant"
            text += "\n" if self.add_thinking else "\n<think>\n\n</think>\n\n"
        return text
