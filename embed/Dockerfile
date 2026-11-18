FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
WORKDIR /app
COPY embed/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
COPY embed/*.py ./embed/
COPY embed/sscd_disc_mixup.torchscript.pt ./embed/
COPY shared/sscd/ ./sscd/
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app SSCD_MODEL=/app/embed/sscd_disc_mixup.torchscript.pt
CMD ["python", "-m", "embed.worker"]
