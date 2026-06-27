.PHONY: all build test benchmark clean docker

PYTHON := python3
CUDA_HOME ?= /usr/local/cuda

all: build test

build:
	$(PYTHON) setup.py install

test:
	$(PYTHON) -m pytest tests/test_oabq_cuda.py -v

benchmark:
	$(PYTHON) -m scripts.benchmark_oabq

clean:
	rm -rf build/ dist/ *.egg-info __pycache__ .pytest_cache
	find . -name "*.pyc" -delete
	find . -name "*.so" -delete

docker:
	docker build -t oabq-atlas .
	run:
		docker run --gpus all -it -v $(PWD):/workspace oabq-atlas
