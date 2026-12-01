# syntax=docker/dockerfile:1.6
# Build with a local COLMAP sidecar whose immutable ID was used for Gate D.
ARG COLMAP_PARENT=esfo-colmap:3.9.1-cpu
FROM ${COLMAP_PARENT} AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
         libbz2-dev libffi-dev liblzma-dev libssl-dev libsqlite3-dev zlib1g-dev xz-utils \
    && rm -rf /var/lib/apt/lists/*
ADD --checksum=sha256:9c50481faa8c2832329ba0fc8868d0a606a680fc4f60ec48d26ce8e076751fda https://www.python.org/ftp/python/3.10.14/Python-3.10.14.tar.xz /tmp/python.tar.xz
RUN mkdir -p /tmp/cpython \
    && tar -xf /tmp/python.tar.xz -C /tmp/cpython --strip-components=1 \
    && cd /tmp/cpython \
    && ./configure --prefix=/opt/esfo-python --with-ensurepip=install \
    && make -j4 \
    && make install

FROM ${COLMAP_PARENT}
ARG ESFO_GIT_REVISION
ARG ESFO_SOURCE_SHA256
ENV PATH=/opt/esfo-python/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
    PYTHONPATH=/opt/esfo
COPY --from=build /opt/esfo-python /opt/esfo-python
WORKDIR /opt/esfo
COPY README.md pyproject.toml setup.py ./
COPY esfo esfo
COPY tests tests
COPY scripts scripts
# The audit imports from /opt/esfo, so build the extension in that tree.
RUN python3.10 -m pip install --no-cache-dir \
        pip==24.0 setuptools==69.5.1 wheel==0.43.0 Cython==0.29.37 numpy==1.26.4 \
    && python3.10 -m pip install --no-cache-dir --no-build-isolation -e '.[colmap,gtsam]' \
    && python3.10 -m pip check \
    && python3.10 -c 'import bz2, cv2, gtsam, hdbscan, lzma, sqlite3, ssl; from pathlib import Path; from esfo import _efast_native; import esfo.topspin_worker; assert Path(_efast_native.__file__).resolve().parent == Path("/opt/esfo/esfo")'
RUN printf '%s\n' "${ESFO_GIT_REVISION}" > /opt/esfo/git-revision \
    && printf '%s\n' "${ESFO_SOURCE_SHA256}" > /opt/esfo/source-sha256 \
    && python3.10 -c 'from esfo.provenance import source_tree_hash; from pathlib import Path; assert source_tree_hash(".") == Path("source-sha256").read_text().strip()'

LABEL org.esfo.git.revision=${ESFO_GIT_REVISION} \
      org.esfo.source.sha256=${ESFO_SOURCE_SHA256}
