# Slim serving image:  docker build -t axyvora-serve .
#                      docker run -p 8080:8080 -v "$PWD/models:/models:ro" axyvora-serve digits=/models/digits.axm
FROM python:3.12-slim AS build
WORKDIR /src
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY tools/axyvora_build.py ./tools/
COPY src ./src
RUN pip install --no-cache-dir build && python -m build --wheel --outdir /dist

FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OMP_NUM_THREADS=1
RUN useradd --create-home --uid 10001 axyvora
COPY --from=build /dist/*.whl /tmp/
# Serving .axm and .onnx models needs only NumPy, and --grpc-port grpcio. --no-deps leaves out the other
# default dependencies (JAX, Numba, ONNX Runtime, pandas, ...: 0.8 to 0.9 GB).
RUN pip install --no-cache-dir --no-deps /tmp/*.whl \
    && pip install --no-cache-dir --only-binary=:all: "numpy>=1.23" "grpcio>=1.50" \
    && rm -f /tmp/*.whl \
    && axyvora --version
USER axyvora
WORKDIR /home/axyvora
EXPOSE 8080
# /healthz answers without an API key, also when AXYVORA_API_KEYS is set
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD ["python", "-c", "import sys, urllib.request as u; sys.exit(u.urlopen('http://127.0.0.1:8080/healthz', timeout=2).status != 200)"]
ENTRYPOINT ["axyvora", "serve", "--host", "0.0.0.0", "--port", "8080"]
CMD ["--help"]
