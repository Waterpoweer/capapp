
FROM python:3.14.3

# Set working directory inside the container
WORKDIR /capapp

# Copy requirements.txt and install dependencies
COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

# Copy all app source code into the container
COPY . .



# Command to run your app (replace app.py with your entry point)
CMD ["python", "automate_url_captioner.py"]