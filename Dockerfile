# Hugging Face Spaces (Docker SDK). Serves the Streamlit app on port 7860.
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    USE_TF=0 \
    HF_HOME=/home/user/.cache/huggingface \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

# Spaces run containers as uid 1000
RUN useradd -m -u 1000 user
WORKDIR /home/user/app

COPY requirements.txt .
RUN pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu \
 && pip install -r requirements.txt

USER user
COPY --chown=user krishi_rag ./krishi_rag
COPY --chown=user data/index ./data/index
COPY --chown=user data/sources.json ./data/sources.json
COPY --chown=user app.py .

# Bake the embedding model into the image so cold starts don't download it
RUN python -c "import json; from sentence_transformers import SentenceTransformer; \
SentenceTransformer(json.load(open('data/index/meta.json'))['embed_model'])"

EXPOSE 7860
CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.headless=true"]
