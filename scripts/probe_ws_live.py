#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Real-time 80 ms PCM16 WebSocket probe for AmphionLive SGLang-Omni servers."""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import websockets

FRAME_MS = 80
SR_IN = 16000
FRAME_SAMPLES = SR_IN * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2


def read_pcm16_16k(path: Path) -> bytes:
    with wave.open(str(path), "rb") as w:
        assert w.getnchannels() == 1, f"{path}: expected mono"
        assert w.getsampwidth() == 2, f"{path}: expected 16-bit PCM"
        sr = w.getframerate()
        raw = w.readframes(w.getnframes())
    if sr == SR_IN:
        return raw
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32)
    n_out = int(round(len(pcm) * SR_IN / sr))
    x_old = np.linspace(0.0, 1.0, len(pcm), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    resampled = np.interp(x_new, x_old, pcm).clip(-32768, 32767).astype(np.int16)
    return resampled.tobytes()


def write_wav(path: Path, pcm: bytes, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm)


def query_gpu_mem_mib(gpu_index: int = 0) -> tuple[int, list[str]]:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_uuid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    gpu_out = subprocess.check_output(
        [
            "nvidia-smi",
            f"--id={gpu_index}",
            "--query-gpu=uuid,memory.used",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, total_used = [x.strip() for x in gpu_out.split(",")]
    procs = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 3 and parts[1] == uuid:
            procs.append(f"pid={parts[0]}:{parts[2]}MiB")
    return int(total_used), procs


async def run_probe(args: argparse.Namespace) -> None:
    audio_bytes = read_pcm16_16k(args.wav)
    speech_end_s = len(audio_bytes) / (SR_IN * 2)
    tail_silence = bytes(int(args.tail_seconds * SR_IN) * 2)
    stream_bytes = audio_bytes + tail_silence
    total_frames = (len(stream_bytes) + FRAME_BYTES - 1) // FRAME_BYTES

    peak_gpu_total = 0
    peak_procs: list[str] = []
    stop_poll = asyncio.Event()

    async def poll_vram() -> None:
        nonlocal peak_gpu_total, peak_procs
        while not stop_poll.is_set():
            try:
                used, procs = query_gpu_mem_mib(args.gpu)
                if used > peak_gpu_total:
                    peak_gpu_total = used
                    peak_procs = procs
            except Exception:
                pass
            await asyncio.sleep(0.25)

    start_payload = {
        "type": "session.start",
        "mode": args.mode,
        "prompt_language": "en",
        "voice": args.voice,
    }
    if args.instructions:
        start_payload["instructions"] = args.instructions

    recv_audio = bytearray()
    events: list[dict] = []
    text_parts: list[str] = []
    tool_calls: list[dict] = []
    t_first_audio: float | None = None
    t_first_text: float | None = None
    t_stream_start = 0.0
    output_sr = 48000
    chunk_times: list[float] = []

    poll_task = asyncio.create_task(poll_vram())
    try:
        async with websockets.connect(args.url, max_size=16 * 1024 * 1024) as ws:
            await ws.send(json.dumps(start_payload))
            ready = json.loads(await ws.recv())
            if ready.get("type") != "session.ready":
                raise RuntimeError(f"Expected session.ready, got: {ready}")
            output_sr = int(ready.get("output_sample_rate", 48000))
            print("READY:", json.dumps(ready))

            done_recv = asyncio.Event()

            async def sender() -> None:
                nonlocal t_stream_start
                t_stream_start = time.monotonic()
                for i in range(total_frames):
                    chunk = stream_bytes[i * FRAME_BYTES : (i + 1) * FRAME_BYTES]
                    if len(chunk) < FRAME_BYTES:
                        chunk += bytes(FRAME_BYTES - len(chunk))
                    await ws.send(chunk)
                    target = t_stream_start + (i + 1) * (FRAME_MS / 1000.0)
                    delay = target - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                await ws.send(json.dumps({"type": "session.end"}))
                # Wait briefly for any trailing output after session.end
                await asyncio.sleep(1.5)
                done_recv.set()

            async def receiver() -> None:
                nonlocal t_first_audio, t_first_text
                try:
                    while not done_recv.is_set():
                        try:
                            msg = await asyncio.wait_for(ws.recv(), timeout=0.5)
                        except asyncio.TimeoutError:
                            continue
                        now = time.monotonic()
                        if isinstance(msg, (bytes, bytearray)):
                            if t_first_audio is None:
                                t_first_audio = now - t_stream_start
                            chunk_times.append(now)
                            recv_audio.extend(msg)
                        else:
                            ev = json.loads(msg)
                            events.append(ev)
                            et = ev.get("type", "")
                            if et in (
                                "reply.text",
                                "response.text.delta",
                                "text.delta",
                                "transcript.delta",
                                "assistant.text",
                            ):
                                piece = ev.get("delta") or ev.get("text") or ""
                                if piece:
                                    if t_first_text is None:
                                        t_first_text = now - t_stream_start
                                    text_parts.append(str(piece))
                            elif et in ("tool_call", "tool.call", "response.tool_call", "function_call"):
                                tool_calls.append(ev)
                            if et != "audio.chunk":
                                print(f"  [{now - t_stream_start:6.2f}s] {json.dumps(ev)[:300]}")
                except websockets.ConnectionClosed:
                    pass

            await asyncio.gather(sender(), receiver())
    finally:
        stop_poll.set()
        await poll_task

    if args.out and recv_audio:
        write_wav(args.out, bytes(recv_audio), output_sr)

    audio_dur = len(recv_audio) / (output_sr * 2) if recv_audio else 0.0
    pcm_f = (
        np.frombuffer(bytes(recv_audio), dtype=np.int16).astype(np.float32) / 32768.0
        if recv_audio
        else np.zeros(1, dtype=np.float32)
    )
    rms = float(np.sqrt(np.mean(pcm_f * pcm_f)))
    rms_db = 20.0 * np.log10(max(rms, 1e-7))
    event_types = sorted({e.get("type", "?") for e in events})
    print("\n=== SUMMARY ===")
    print(f"Input speech dur : {speech_end_s:.2f}s (+{args.tail_seconds:.1f}s tail)")
    print(f"First text       : {f'{t_first_text:.2f}s (after_speech={t_first_text - speech_end_s:+.2f}s)' if t_first_text is not None else 'none'}")
    print(f"First audio      : {f'{t_first_audio:.2f}s (after_speech={t_first_audio - speech_end_s:+.2f}s)' if t_first_audio is not None else 'none'}")
    print(f"Output audio dur : {audio_dur:.2f}s @ {output_sr} Hz ({len(chunk_times)} chunks, rms={rms_db:.1f} dBFS)")
    print(f"Event types      : {event_types}")
    print(f"Text parts       : {''.join(text_parts)!r}")
    print(f"Tool calls       : {json.dumps(tool_calls)}")
    print(f"Peak GPU {args.gpu} total: {peak_gpu_total} MiB ({', '.join(peak_procs)})")
    if args.out and recv_audio:
        print(f"Saved reply WAV  : {args.out}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="ws://127.0.0.1:8765/ws/amphionlive")
    p.add_argument("--wav", type=Path, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--mode", default="qa")
    p.add_argument("--voice", default="serena")
    p.add_argument("--instructions", default=None)
    p.add_argument("--tail-seconds", type=float, default=10.0)
    p.add_argument("--gpu", type=int, default=0)
    args = p.parse_args()
    asyncio.run(run_probe(args))


if __name__ == "__main__":
    main()
