FROM python:3.10-slim

# 1) Set thư mục làm việc trong container
WORKDIR /app

# 2) Cài vài package hệ thống tối thiểu (git để sentence-transformers tải model)
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# 3) Copy requirements trước để tận dụng cache layer
COPY requirements.txt .

# 4) Cài dependencies
RUN pip install --no-cache-dir -r requirements.txt

# 5) Copy source + data vào container
COPY app.py .
COPY data.jsonl .

# 6) Mở port Gradio
EXPOSE 7860

# 7) Run app
CMD ["python", "app.py"]
