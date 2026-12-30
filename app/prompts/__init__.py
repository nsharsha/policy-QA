import os

_DIR = os.path.dirname(__file__)


def load_prompt(name):
    """Read app/prompts/<name>.txt. Prompts are versioned by file name (answer_v1, answer_v2, ...)."""
    with open(os.path.join(_DIR, f"{name}.txt")) as f:
        return f.read().strip()
