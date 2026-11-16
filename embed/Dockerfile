FROM pytorch/pytorch:2.3.1-cuda12.1-cudnn8-runtime
WORKDIR /app
RUN pip install --no-cache-dir 'Pillow>=10' 'torchvision==0.18.1' 'boto3>=1.34,<2' 'redis>=5,<7'
COPY *.py ./
COPY sscd_disc_mixup.torchscript.pt ./
ENV PYTHONUNBUFFERED=1 PYTHONPATH=/app SSCD_MODEL=/app/sscd_disc_mixup.torchscript.pt
EXPOSE 8101
CMD ["python", "feature_service.py"]
