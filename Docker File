FROM python:3.10-slim

# Set up a new user named "user" with UID 1000

RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
 PATH=/home/user/.local/bin:$PATH

# Set the working directory

WORKDIR $HOME/app

# Copy requirements and install them

COPY --chown=user requirements.txt $HOME/app/requirements.txt
RUN pip install --no-cache-dir --upgrade -r requirements.txt

# Copy the rest of your application code

COPY --chown=user . $HOME/app

# Expose port 7860 (Hugging Face Spaces expects port 7860 by default)

EXPOSE 7860

# Run the FastAPI app using uvicorn on port 7860

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
