FROM pytorch/pytorch:2.1.0-cuda12.1-cudnn8-runtime

RUN pip install --no-cache-dir torchvision wandb pillow

WORKDIR /app
COPY train.py .

CMD ["python", "train.py"]
