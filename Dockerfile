FROM freqtradeorg/freqtrade:2026.11

# PyTorch CPU: alcanza para velas de 1h y evita pelear con CUDA en la Jetson
RUN pip install --user --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --user --no-cache-dir einops==0.8.1 huggingface_hub==0.33.1 safetensors==0.6.2 tqdm

# Código de Kronos fijado a un commit
ENV KRONOS_SHA=67b630e67f6a18c9e9be918d9b4337c960db1e9a
RUN python -c "import os,io,tarfile,urllib.request as u; s=os.environ['KRONOS_SHA']; d=u.urlopen(f'https://github.com/shiyu-coder/Kronos/archive/{s}.tar.gz').read(); tarfile.open(fileobj=io.BytesIO(d)).extractall('/tmp/k'); os.rename(f'/tmp/k/Kronos-{s}','/freqtrade/kronos')"
ENV PYTHONPATH=/freqtrade/kronos
