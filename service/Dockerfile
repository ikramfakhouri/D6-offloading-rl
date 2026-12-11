FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MQTT_HOST=mosquitto \
    MQTT_PORT=1883 \
    MODEL_PATH=/app/models/dqn_charge_moyenne.zip \
    AGENT=DQN

WORKDIR /app

COPY service/requirements.txt /app/service/requirements.txt
RUN pip install --no-cache-dir -r /app/service/requirements.txt

COPY service/ /app/service/
COPY agents/ /app/agents/
COPY env/ /app/env/
COPY configs/nodes.yaml /app/configs/nodes.yaml
COPY configs/tasks.yaml /app/configs/tasks.yaml

# Le dossier models/ est monté en volume au lancement (-v ./models:/app/models:ro)
# ou copié si besoin : COPY models/ /app/models/
RUN mkdir -p /app/models && \
    useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app

USER appuser

CMD ["python", "-m", "service.decision_service"]
