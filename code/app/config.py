import os
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent.parent
REPO_DIR = CODE_DIR.parent


def load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


load_env_file(CODE_DIR / ".env")

DATA_DIR = Path(os.environ.get("DATA_DIR", str(REPO_DIR))).resolve()
ORCHESTRATOR_MODEL = os.environ.get("ORCHESTRATOR_MODEL", "openai/gpt-oss-120b")
SPECIALIST_MODEL = os.environ.get("SPECIALIST_MODEL", "openai/gpt-oss-120b")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
APPROVAL_THRESHOLD = 500_000.0
