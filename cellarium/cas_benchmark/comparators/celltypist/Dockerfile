FROM python:3.11-slim

# CPU-only. scikit-learn 1.2.2 (matches the CellTypist models) has no Python 3.12 wheels and needs numpy<2.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --only-binary :all: -r /tmp/requirements.txt

COPY run.py /scripts/run.py

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /scripts

# Models are mounted read-only and passed via --model-path; never downloaded. CellTypist creates
# its cache directories under $HOME on import.
ENV HOME=/home/appuser

USER appuser
ENTRYPOINT ["python", "/scripts/run.py"]
