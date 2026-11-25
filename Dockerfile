FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY embed/*.py ./embed/
COPY embed/all-layers-b4096-linear-projection-optimized.torchscript.pt ./embed/
COPY --from=utils-src /truehero/ ./truehero/
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app MODEL=/app/embed/all-layers-b4096-linear-projection-optimized.torchscript.pt
CMD ["python", "-m", "embed.worker"]
