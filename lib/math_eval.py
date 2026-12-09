"""Math prompt, answer extraction and grading, plus the MATH datasets.

The grading logic (what counts as the final answer, how two answers are normalised and compared) is
ported unchanged from Chapter 3 of Raschka's "Build a Reasoning Model (From Scratch)" (code under
Apache 2.0, https://github.com/rasbt/reasoning-from-scratch). It must not drift: every accuracy in
this repo is only comparable with the others if the grader is the same. `python -m lib.check_lib`
compares it with the official functions on a set of answer pairs.
"""

import json
import re
from pathlib import Path
from tokenize import TokenError

from sympy import simplify
from sympy.core.sympify import SympifyError
from sympy.parsing import sympy_parser as spp
from sympy.polys.polyerrors import PolynomialError

from lib.runtime import DATA_DIR, download

RE_NUMBER = re.compile(r"-?(?:\d+/\d+|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)")

LATEX_FIXES = [  # LaTeX formatting to be replaced
    (r"\\left\s*", ""),
    (r"\\right\s*", ""),
    (r"\\,|\\!|\\;|\\:", ""),
    (r"\\cdot", "*"),
    (r"\u00B7|\u00D7", "*"),
    (r"\\\^\\circ", ""),
    (r"\\dfrac", r"\\frac"),
    (r"\\tfrac", r"\\frac"),
    (r"°", ""),
]

RE_SPECIAL = re.compile(r"<\|[^>]+?\|>")  # strip chat special tokens like <|assistant|>
SUPERSCRIPT_MAP = {
    "⁰": "0", "¹": "1", "²": "2", "³": "3", "⁴": "4",
    "⁵": "5", "⁶": "6", "⁷": "7", "⁸": "8", "⁹": "9",
    "⁺": "+", "⁻": "-", "⁽": "(", "⁾": ")",
}

MATH500_URL = ("https://raw.githubusercontent.com/rasbt/reasoning-from-scratch/main/ch03/"
               "01_main-chapter-code/math500_test.json")
MATH_TRAIN_URLS = [
    "https://raw.githubusercontent.com/rasbt/math_full_minus_math500/refs/heads/main/math_full_minus_math500.json",
    "https://f001.backblazeb2.com/file/reasoning-from-scratch/MATH/math_full_minus_math500.json",
]


def render_prompt(question):
    """The prompt template used for every evaluation and training run in the book."""
    return (
        "You are a helpful math assistant.\n"
        "Answer the question and write the final result on a new line as:\n"
        "\\boxed{ANSWER}\n\n"
        f"Question:\n{question}\n\nAnswer:"
    )


# --- answer extraction --------------------------------------------------------------------

def get_last_boxed(text):
    """Content of the last \\boxed{...} (nested braces allowed), or None."""
    start = text.rfind(r"\boxed")
    if start == -1:
        return None
    i = start + len(r"\boxed")
    while i < len(text) and text[i].isspace():
        i += 1
    if i >= len(text) or text[i] != "{":
        return None
    i += 1
    depth, content_start = 1, i
    while i < len(text) and depth > 0:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth != 0:  # unbalanced braces
        return None
    return text[content_start:i - 1]


def extract_final_candidate(text, fallback="number_then_full"):
    """The last \\boxed{} answer if there is one. Otherwise, depending on `fallback`: the last number in the
    text, then the whole text ("number_then_full"), only the last number ("number_only"), or nothing (None)."""
    result = ""
    if text:
        boxed = get_last_boxed(text.strip())
        if boxed:
            result = boxed.strip().strip("$ ")
        elif fallback in ("number_then_full", "number_only"):
            numbers = RE_NUMBER.findall(text)
            if numbers:
                result = numbers[-1]
            elif fallback == "number_then_full":
                result = text
    return result


# --- answer comparison --------------------------------------------------------------------

def normalize_text(text):
    if not text:
        return ""
    text = RE_SPECIAL.sub("", text).strip()

    # strip leading multiple-choice labels, e.g. "c. 3" -> "3", "b: 2" -> "2"
    match = re.match(r"^[A-Za-z]\s*[.:]\s*(.+)$", text)
    if match:
        text = match.group(1)

    # remove angle-degree markers
    text = re.sub(r"\^\s*\{\s*\\circ\s*\}", "", text)
    text = re.sub(r"\^\s*\\circ", "", text)
    text = text.replace("°", "")

    # unwrap \text{...} if the whole string is wrapped
    match = re.match(r"^\\text\{(?P<x>.+?)\}$", text)
    if match:
        text = match.group("x")

    # strip inline/display math wrappers \( \) \[ \]
    text = re.sub(r"\\\(|\\\)|\\\[|\\\]", "", text)

    # light LaTeX canonicalisation
    for pattern, replacement in LATEX_FIXES:
        text = re.sub(pattern, replacement, text)

    # unicode superscripts -> exponent form (2² -> 2**2)
    def convert_superscripts(s, base=None):
        converted = "".join(SUPERSCRIPT_MAP.get(ch, ch) for ch in s)
        return converted if base is None else f"{base}**{converted}"

    text = re.sub(
        r"([0-9A-Za-z\)\]\}])([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)",
        lambda m: convert_superscripts(m.group(2), base=m.group(1)),
        text,
    )
    text = convert_superscripts(text)

    # numbers and roots
    text = text.replace("\\%", "%").replace("$", "").replace("%", "")
    text = re.sub(r"\\sqrt\s*\{([^}]*)\}", lambda m: f"sqrt({m.group(1)})", text)
    text = re.sub(r"\\sqrt\s+([^\\\s{}]+)", lambda m: f"sqrt({m.group(1)})", text)

    # fractions
    text = re.sub(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", lambda m: f"({m.group(1)})/({m.group(2)})", text)
    text = re.sub(r"\\frac\s+([^\s{}]+)\s+([^\s{}]+)", lambda m: f"({m.group(1)})/({m.group(2)})", text)

    # exponents and mixed numbers
    text = text.replace("^", "**")
    text = re.sub(r"(?<=\d)\s+(\d+/\d+)", lambda m: "+" + m.group(1), text)

    # 1,234 -> 1234
    text = re.sub(r"(?<=\d),(?=\d\d\d(\D|$))", "", text)

    return text.replace("{", "").replace("}", "").strip().lower()


def sympy_parser(expr):
    if expr is None or len(expr) > 2000:  # do not choke on long garbage answers
        return None
    try:
        return spp.parse_expr(
            expr,
            transformations=(*spp.standard_transformations, spp.implicit_multiplication_application),
            evaluate=True,  # so that simple constants simplify (2+3 -> 5)
        )
    except (SympifyError, SyntaxError, TypeError, AttributeError, IndexError, TokenError, ValueError,
            PolynomialError):
        return None


def equality_check(expr_gtruth, expr_pred):
    if expr_gtruth == expr_pred:  # identical strings
        return True
    gtruth, pred = sympy_parser(expr_gtruth), sympy_parser(expr_pred)
    if gtruth is not None and pred is not None:
        try:
            return simplify(gtruth - pred) == 0
        except (SympifyError, TypeError):
            pass
    return False


def split_into_parts(text):
    """"(a, b)" or "[a, b]" -> ["a", "b"]; anything else -> [text]; empty -> []."""
    if not text:
        return []
    if len(text) >= 2 and text[0] in "([" and text[-1] in ")]" and "," in text[1:-1]:
        items = [p.strip() for p in text[1:-1].split(",")]
        if all(items):
            return items
    return [text]


def grade_answer(pred_text, gt_text):
    """True if the prediction is mathematically equal to the ground truth (part by part for tuples)."""
    if pred_text is None or gt_text is None:
        return False
    gt_parts = split_into_parts(normalize_text(gt_text))
    pred_parts = split_into_parts(normalize_text(pred_text))
    if gt_parts and pred_parts and len(gt_parts) == len(pred_parts):
        return all(equality_check(gt, pred) for gt, pred in zip(gt_parts, pred_parts))
    return False


def reward_boxed(answer_text, ground_truth):
    """RLVR reward: 1.0 if the last \\boxed{} answer is correct, else 0.0. No box -> 0.0 (an implicit
    format reward: the number fallback used in evaluation is not used here)."""
    extracted = extract_final_candidate(answer_text, fallback=None)
    if not extracted:
        return 0.0
    return float(grade_answer(extracted, ground_truth))


# --- datasets -----------------------------------------------------------------------------

def _load_or_download(local_path, urls):
    local_path = Path(local_path)
    download(urls, local_path)  # no-op if the file exists
    return json.loads(local_path.read_text(encoding="utf-8"))


def load_math500_test(local_path=DATA_DIR / "math500_test.json"):
    """MATH-500: 500 test problems, each {"problem", "answer", ...} (0.5 MB, downloaded once)."""
    return _load_or_download(local_path, [MATH500_URL])


def load_math_train(local_path=DATA_DIR / "math_train.json"):
    """The 12,000 MATH problems that are not in MATH-500 (11 MB, downloaded once)."""
    return _load_or_download(local_path, MATH_TRAIN_URLS)
