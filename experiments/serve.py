"""Start a vLLM server for a backend config (``backend.serve``) on this machine."""

import os
import shlex
import subprocess
import hydra


@hydra.main(version_base=None, config_path="../conf", config_name="serve")
def main(cfg):
    """Assemble and run the ``vllm serve`` command."""
    s = cfg.backend.serve
    cmd = ["vllm", "serve", s.model_path, "--served-model-name", s.served_model_name, "--host", s.host, "--port", str(s.port), "--tensor-parallel-size", str(s.tensor_parallel_size), "--pipeline-parallel-size", str(s.pipeline_parallel_size), "--data-parallel-size", str(s.data_parallel_size), "--max-model-len", str(s.max_model_len)]
    cmd += ["--distributed-executor-backend", s.distributed_executor_backend] if s.distributed_executor_backend else []
    cmd += list(s.extra_args)
    print(shlex.join(cmd))
    if cfg.run:
        subprocess.run(cmd, env={**os.environ, **({"CUDA_VISIBLE_DEVICES": str(s.gpus)} if s.gpus is not None else {})}, check=True)


if __name__ == "__main__":
    main()
