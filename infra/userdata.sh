#!/bin/bash
# Ported + adapted from 03-energy-based-ising/infra/userdata.sh (house AWS pattern).
set -x
exec > /var/log/mzi-sweep.log 2>&1

# Hard watchdog: terminate within 6 h no matter what happens below.
( sleep 21600; shutdown -h now ) &

# Avoid BLAS/process oversubscription -- one numpy thread per pool worker.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

BUCKET=3body-compute-290318
PREFIX=photonic-mzi-mesh

cleanup() {
  aws s3 cp /var/log/mzi-sweep.log s3://$BUCKET/$PREFIX/out/run.log || true
  shutdown -h now
}
trap cleanup EXIT

dnf install -y python3-pip
pip3 install numpy

mkdir -p /opt/mzi && cd /opt/mzi
aws s3 cp s3://$BUCKET/$PREFIX/code/ . --recursive

NPROC=$(nproc) python3 sweep.py --seeds 20 --epochs 400 --modes 4,6,8 --nproc $(nproc) --out sweep_scaled.json
aws s3 cp /opt/mzi/sweep_scaled.json s3://$BUCKET/$PREFIX/out/sweep_scaled.json
# trap(EXIT) uploads the log and terminates the instance.
