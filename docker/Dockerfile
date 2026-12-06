# Official Python image, pulled from the ECR Public Gallery to avoid Docker Hub rate limits.
FROM public.ecr.aws/docker/library/python:3.12-slim

# PYTHONUNBUFFERED sends logs straight to CloudWatch. PYTHONDONTWRITEBYTECODE stops Python
# writing .pyc files. PATH lets SageMaker find the train and serve programs, which it
# starts with "docker run <image> train" and "docker run <image> serve".
ENV PYTHONUNBUFFERED=TRUE \
    PYTHONDONTWRITEBYTECODE=TRUE \
    PATH="/opt/program:${PATH}"

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

COPY anomaly_model /opt/program
WORKDIR /opt/program
RUN chmod +x serve train
