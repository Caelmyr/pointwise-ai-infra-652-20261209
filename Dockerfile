FROM python:3.11-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1
COPY pageorigin /app/pageorigin
COPY pilot /app/pilot
COPY tools /app/tools
COPY cases /app/cases
COPY tests /app/tests
COPY requirements.txt /app/requirements.txt
ENTRYPOINT ["python", "-B", "pilot/page_origin.py"]
CMD ["--help"]
