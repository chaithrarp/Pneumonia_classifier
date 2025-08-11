# Use an official Python runtime as a parent image
FROM python:3.8-slim

# Set the working directory in the container
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy only the requirements first to leverage Docker cache
COPY deployment/requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the specific files needed for inference
COPY models/ /app/models/
COPY src/ /app/src/
COPY config.yaml /app/
COPY deployment/app.py /app/

# Set environment variables
ENV MODEL_PATH=/app/models/best_model.h5
ENV CONFIG_PATH=/app/config.yaml
ENV PYTHONPATH=/app

# Create a non-root user and switch to it
RUN useradd -m appuser && chown -R appuser /app
USER appuser

# Expose the port the app runs on
EXPOSE 8080

# Command to run the application
CMD ["gunicorn", "--bind", "0.0.0.0:8080", "--workers", "3", "app:app"]
