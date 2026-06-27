FROM python:3.10-slim

WORKDIR /app

# llama-cpp-python requires a C++ compiler to build its native wheels securely
RUN apt-get update && apt-get install -y build-essential gcc g++ && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip
COPY requirements.txt .
# Setting CMAKE_ARGS to default to standard CPU builds if specialized hardware isn't detected
RUN CMAKE_ARGS="-DLLAMA_METAL=off -DLLAMA_CUDA=off" pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8004

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8004"]
