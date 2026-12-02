FROM python:3.13-slim
COPY requirements.txt /tmp/requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements.txt
WORKDIR /project/hpc_benchmarks
ENV PYTHONPATH=/project/code \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    BLIS_NUM_THREADS=1 \
    SUMMA2D_BLOCK=256 \
    SUMMA2D_LOOKAHEAD=2
ENTRYPOINT ["python", "-u", "docker_runtime.py"]
