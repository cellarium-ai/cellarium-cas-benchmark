FROM python:3.10-slim

# Only the packages the inference path imports are pinned; their transitive deps
# resolve freely. Binary wheels only: fail rather than silently build or switch
# versions. CPU TensorFlow 1.x-style graph code (tf.compat.v1) runs on 2.15.
RUN pip install --no-cache-dir --only-binary :all: \
    "tensorflow-cpu==2.15.1" \
    "numpy==1.26.4" \
    "scipy==1.11.4" \
    "scikit-learn==1.3.2" \
    "anndata==0.10.8" \
    "pandas==2.2.3" \
    "click==8.1.8"

# OnClass 1.3 declares sentence-transformers, scanorama and embedding-training
# dependencies. The pretrained inference path (OnClassModel, BilinearNN,
# OnClass_utils) imports only numpy, scipy, scikit-learn, anndata and TensorFlow,
# so install it without its declared dependencies.
RUN pip install --no-cache-dir --no-deps "OnClass==1.3"

COPY run.py /scripts/run.py

RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /scripts

USER appuser
ENTRYPOINT ["python", "/scripts/run.py"]
