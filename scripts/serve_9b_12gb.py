#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Serve AmphionLive-1.0 9B (<= 12 GB config) over /ws/amphionlive on port 8765."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from pathlib import Path

import uvicorn

from sglang_omni.client import Client
from sglang_omni.config.manager import ConfigManager
from sglang_omni.models.amphionlive.amphion_ws import create_amphion_ws_app
from sglang_omni.pipeline.mp_runner import MultiProcessPipelineRunner

logger = logging.getLogger("serve_9b_12gb")


async def run(config_path: Path, model_path: str | None, host: str, port: int) -> None:
    mgr = ConfigManager.from_file(str(config_path))
    if model_path:
        cfg = mgr.merge_config({"model_path": model_path})
    else:
        cfg = mgr.config
    assert cfg is not None
    logger.info(
        "Stages: %s",
        [(s.name, s.process, s.gpu, s.gpu_memory_fraction) for s in cfg.stages],
    )
    os.environ.setdefault(
        "TORCH_EXTENSIONS_DIR",
        "/home/sweaterdog/scribe-build/.toolchain/d2/amphion/tmp/torch_ext",
    )
    runner = MultiProcessPipelineRunner(cfg)
    await runner.start(timeout=float(os.environ.get("SGLANG_OMNI_STARTUP_TIMEOUT", "600")))
    try:
        client = Client(runner.coordinator)
        app = create_amphion_ws_app(client=client, pipeline_config=cfg)
        config = uvicorn.Config(app, host=host, port=port, log_level="info")
        server = uvicorn.Server(config)
        logger.info(f"Serving AmphionLive-1.0 9B on ws://{host}:{port}/ws/amphionlive")
        await server.serve()
    finally:
        await runner.stop()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    p = argparse.ArgumentParser()
    p.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent.parent
        / "examples/configs/amphionlive_9b_12gb.yaml",
    )
    p.add_argument("--model-path", default=None)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    asyncio.run(run(args.config, args.model_path, args.host, args.port))


if __name__ == "__main__":
    main()
