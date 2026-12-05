# Extends the official challenge image with the SO-101 bridge. Only adds files;
# Isaac Sim, torch and the challenge code are untouched. Build from the
# so101_bridge folder:   docker build -f docker/Dockerfile -t phyrc-so101 .
# Then run the challenge with:   PHYRC_IMAGE=phyrc-so101 ./run.sh gui --training-record 1
# Use it ONLY for collecting demonstrations; evaluate and submit with the official image.
FROM phyrc-2027:isaac-6.0.1
USER root
COPY so101_bridge /opt/so101/so101_bridge
COPY tpgmm /opt/so101/tpgmm
COPY docker/sitecustomize.py /opt/so101/sitecustomize.py
RUN chmod -R a+rX /opt/so101
USER isaac-sim
ENV PYTHONPATH=/opt/so101:/opt/isaac-compat
