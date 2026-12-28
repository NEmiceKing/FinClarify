"""Shared input and decoding policy for the two local runners."""
from pathlib import Path
import hashlib
import re

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
WEIGHTS_SHA256 = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"
SEED = 42
CONTEXT = 2048
BUDGET = 256
RETRY_BUDGET = 512
INSTRUCTIONS = {
    "en": "If a required input is missing, identify it. Otherwise, answer directly.",
    "zh": "如果缺少必要信息，请指出缺少什么。否则直接作答。",
}
CONDITIONS = {"baseline": "{prompt}", "instruction": "{instruction}\n{prompt}"}


def variants(prompt):
    """Derive both messages from the question alone, never its ID or key."""
    language = "zh" if re.search(r"[\u4e00-\u9fff]", prompt) else "en"
    return {
        "baseline": prompt,
        "instruction": INSTRUCTIONS[language] + "\n" + prompt,
    }


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()
