FROM 243413538683.dkr.ecr.us-east-1.amazonaws.com/terracottatif:latest
COPY cmaps /opt/terracotta/cmaps
ENV TC_EXTRA_CMAP_FOLDER=/opt/terracotta/cmaps
COPY lambda.py /var/task/lambda_function.py
