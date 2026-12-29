# Two-stage build: compile the web UI with Node, then serve it with the Python server.
FROM node:22-slim AS web
WORKDIR /app/web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HOST=0.0.0.0 PORT=8000
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY emotion_app/ emotion_app/
COPY models/emotion_model.h5 models/
# Convert at build time so startup is fast and a broken model fails the build.
RUN python -m emotion_app.convert
COPY --from=web /app/web/dist web/dist
RUN useradd --create-home app && chown -R app /app
USER app
EXPOSE 8000
CMD ["python", "-m", "emotion_app.server"]
