FROM public.ecr.aws/docker/library/python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY indicators.py .
COPY atr_get_top_500.py .
COPY scan_daily_500atr_v3.py .

# No CMD/ENTRYPOINT here — the EventBridge Scheduler target overrides the
# container command per task (universe builder vs. daily scanner), so one
# image serves both jobs.
