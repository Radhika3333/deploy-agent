FROM python:3.12-slim
                                                                                            
WORKDIR /app
                                                                                            
# Install dependencies                                                                     
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY doc_qa.py .
COPY documents/ ./documents/
                                                                                            
# Non-root user (security best practice — you did this for Zenohire!)                         
RUN groupadd -r appuser && useradd -r -g appuser appuser                                      
RUN chown -R appuser:appuser /app                                                             
USER appuser                                                                               
                                                                                            
# Run the application                                                                      
CMD ["python3", "doc_qa.py"]