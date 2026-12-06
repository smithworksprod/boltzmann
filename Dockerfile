FROM ubuntu:26.04
RUN apt-get update \
 && apt-get install -y --no-install-recommends python3-numpy python3-pygame python3-pip \
 && rm -rf /var/lib/apt/lists/*
# default Linux wheel ships its own CUDA libraries; the host only supplies the driver
RUN pip install --no-cache-dir --break-system-packages torch
ADD https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz \
    https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz \
    https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz \
    https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz \
    /data/
ENV PYTHONUNBUFFERED=1
WORKDIR /app
CMD ["python3", "boltzmann.py"]
