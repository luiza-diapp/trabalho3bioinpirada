#!/bin/bash

# script para executar o algoritmo NSA com diferentes configurações de parâmetros

mkdir -p results

NUM_RUNS=3
NUM_DETECTORS="1000 2000 4000 8000 16000 32000"
SIZES_RADIUS="0.01 0.1 0.5 1.0 2.0 5.0 8.0 10.0 12.0 15.0 20.0"

for n in $NUM_DETECTORS; do
    for r in $SIZES_RADIUS; do
        echo "Executando NSA com $n detectores e raio $r"
        for i in $(seq 1 $NUM_RUNS); do
            echo "Iteração $i"
            python3 nsa-parallel.py --num-detectors $n --self-radius $r --nthreads 16 >> results/nsa-det${n}-radius${r}.txt
        done
    done
done