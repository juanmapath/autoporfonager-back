FROM python:3.12-slim

# Install system dependencies (build tools, curl, libpq)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    libpq-dev \
    gcc \
    bash \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy source code and package metadata (README.md, pyproject.toml, apps, core, config)
COPY . .

# Install Python dependencies (editable install avoids duplicating apps/ in site-packages)
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -e .

# Ensure start script is executable and uses LF line endings
RUN sed -i 's/\r$//' start.sh && chmod +x start.sh

EXPOSE 8000

ENV PYTHONUNBUFFERED=1 \
    DJANGO_SETTINGS_MODULE=config.settings.prod \
    PORT=8000

CMD ["bash", "start.sh"]
