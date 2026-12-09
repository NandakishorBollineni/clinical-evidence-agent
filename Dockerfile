FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY backend.py backend-ui.html evidence.json ./
EXPOSE 7860
CMD ["uvicorn", "backend:app", "--host", "0.0.0.0", "--port", "7860"]
