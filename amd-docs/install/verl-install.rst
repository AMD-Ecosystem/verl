.. meta::
  :description: installing verl for ROCm
  :keywords: installation instructions, Docker, AMD, ROCm, verl

.. _verl-on-rocm-installation:

********************************************************************
verl on ROCm installation
********************************************************************

System requirements
====================================================================

To use verl `0.9.1 <https://github.com/volcengine/verl/releases/tag/v0.9.1>`__, you need the following prerequisites:

- **ROCm version:** `10.2.0 <https://rocm.docs.amd.com/en/docs-10.2.0/>`__
- **Operating system:** Ubuntu 24.04
- **GPU platform:** AMD Instinct™ MI300X, MI325X, MI350X, and MI355X
- **PyTorch:** `2.16.0 <https://hub.docker.com/r/rocm/primus/tags?name=v26.9.1-pytorch2.16-te2.20>`__
- **Python:** `3.12 <https://www.python.org/downloads/release/python-31216/>`__
- **vLLM:** `0.32.0 <https://github.com/vllm-project/vllm/releases/tag/v0.32.0>`__
- **SGLang:** `0.5.23 <https://github.com/sgl-project/sglang/releases/tag/v0.5.23>`__
- **Ray:** `2.60.1 <https://github.com/ray-project/ray/releases/tag/ray-2.60.1>`__ (recommended version, preinstalled in the Docker image)

Install verl
====================================================================

To run verl with ROCm enabled, build from source using the provided Dockerfile.

Build verl from source
--------------------------------------------------------------------

1. Clone the verl repository containing the Dockerfile:

   .. code-block:: bash

      git clone --recursive --branch release/0.9.1.amd0 https://github.com/AMD-Ecosystem/verl.git
      cd verl/docker/rocm

2. Build the Docker image:

   .. code-block:: bash

      docker build -t verl-release-v0.9.1amd0 -f Dockerfile.rocm .

   No build arguments are required. The default build creates an image with
   verl 0.9.1, vLLM 0.32.0, and Ray, so you don't need to install Ray
   separately. The Dockerfile takes ROCm and PyTorch 2.16.0 from its
   ``rocm/primus:v26.9.1`` base image and installs SGLang 0.5.23 from a
   pinned source commit.

3. Run the Docker container:

   .. code-block:: bash

      mkdir -p $HOME/verl-workspace
      docker run -it \
         --name verl-release \
         --device /dev/kfd \
         --device /dev/dri \
         --privileged \
         --network=host \
         --group-add video \
         --cap-add=SYS_PTRACE \
         --security-opt seccomp=unconfined \
         --shm-size=2048g \
         --ulimit memlock=-1 \
         --ulimit stack=67108864 \
         -v $HOME/verl-workspace:/verl-workspace \
         -w /workspace \
         verl-release-v0.9.1amd0 \
         /bin/bash

   .. note::

      ``--shm-size=2048g`` is the recommended shared-memory allocation for
      large multi-GPU ROCm training in this image.

Test the verl installation
====================================================================

After starting the container, verify that verl and ROCm are working correctly.

1. Confirm that verl is installed:

   .. code-block:: bash

      pip list | grep verl

   Expected output:

   .. code-block:: text

      verl    0.10.0.dev

   ``pip`` reports the package version as ``0.10.0.dev``. This release tracks
   upstream verl 0.9.1, the latest published upstream release.

2. Confirm GPU visibility from the container. On ROCm, PyTorch reports AMD GPUs
   through the CUDA-compatible API:

   .. code-block:: bash

      python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"

   This should print ``True`` and the name of your AMD Instinct GPU (for example,
   ``AMD Instinct MI300X``, ``MI325X``, ``MI350X``, or ``MI355X``).

3. Verify key dependency versions:

   .. code-block:: bash

      python -c "import torch; print('PyTorch', torch.__version__)"
      pip show vllm ray | grep -E '^(Name|Version):'

If all checks pass, proceed to run a verl example or run a PPO or GRPO training
workflow.
