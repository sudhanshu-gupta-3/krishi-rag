"""Create/update the Hugging Face Space and set its GROQ_API_KEY secret.

    python scripts/deploy_space.py <hf-username>/<space-name>

Needs HF_TOKEN (write scope) and GROQ_API_KEY, from the environment or .env.
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import krishi_rag.config  # noqa: E402,F401  (loads .env)
import os  # noqa: E402

from huggingface_hub import HfApi  # noqa: E402

SPACE_README = """---
title: Krishi Sahayak
emoji: 🌾
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Hindi/English RAG over Indian farmer scheme guidelines
---

Bilingual (Hindi / English / Hinglish) question answering over official Indian farmer-welfare
scheme guidelines, with page-level citations. Source code, evaluation and design notes:
{github}
"""

FILES = ["app.py", "Dockerfile", "requirements.txt", "data/sources.json"]
FOLDERS = ["krishi_rag", "data/index"]


def main(repo_id: str, github_url: str = "") -> None:
    token = os.environ["HF_TOKEN"]
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="space", space_sdk="docker", exist_ok=True)

    groq = os.getenv("GROQ_API_KEY")
    if groq:
        api.add_space_secret(repo_id, "GROQ_API_KEY", groq)
    for key in ("GROQ_MODEL",):
        if os.getenv(key):
            api.add_space_variable(repo_id, key, os.environ[key])

    with tempfile.TemporaryDirectory() as tmp:
        readme = Path(tmp) / "README.md"
        readme.write_text(SPACE_README.format(github=github_url or "(GitHub link)"), encoding="utf-8")
        ops_files = [(ROOT / f, f) for f in FILES] + [(readme, "README.md")]
        from huggingface_hub import CommitOperationAdd

        ops = [CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src)) for src, dst in ops_files]
        for folder in FOLDERS:
            for p in sorted((ROOT / folder).rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts:
                    ops.append(CommitOperationAdd(path_in_repo=p.relative_to(ROOT).as_posix(),
                                                  path_or_fileobj=str(p)))
        api.create_commit(repo_id, repo_type="space", operations=ops,
                          commit_message="Deploy Krishi Sahayak")
    print(f"Deployed: https://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "")
