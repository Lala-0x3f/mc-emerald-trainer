from __future__ import annotations

import re
import subprocess
from typing import Any


def _run_text(cmd: list[str]) -> str | None:
    try:
        p = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError:
        return None
    out = (p.stdout or "").strip()
    err = (p.stderr or "").strip()
    if not out and err:
        return err
    return out or None


def _parse_nvidia_smi_header(text: str) -> dict[str, str]:
    driver = None
    cuda = None
    m = re.search(r"Driver Version:\s*([0-9.]+)", text)
    if m:
        driver = m.group(1)
    m = re.search(r"CUDA Version:\s*([0-9.]+)", text)
    if m:
        cuda = m.group(1)
    out: dict[str, str] = {}
    if driver:
        out["driver_version"] = driver
    if cuda:
        out["cuda_version"] = cuda
    return out


def _parse_nvidia_smi_query_line(line: str) -> dict[str, Any]:
    # csv,noheader,nounits: name, driver_version, memory.total, memory.used, utilization.gpu, temperature.gpu
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 6:
        return {}
    name, driver, mem_total, mem_used, util, temp = parts[:6]
    out: dict[str, Any] = {"gpu_name": name, "driver_version": driver}
    try:
        out["memory_total_mb"] = int(float(mem_total))
    except Exception:
        out["memory_total_mb"] = None
    try:
        out["memory_used_mb"] = int(float(mem_used))
    except Exception:
        out["memory_used_mb"] = None
    try:
        out["utilization_gpu_pct"] = int(float(util))
    except Exception:
        out["utilization_gpu_pct"] = None
    try:
        out["temperature_c"] = int(float(temp))
    except Exception:
        out["temperature_c"] = None
    return out


def get_system_info() -> dict[str, Any]:
    info: dict[str, Any] = {"torch": {}, "nvidia_smi": None}
    try:
        import torch

        info["torch"] = {
            "version": getattr(torch, "__version__", None),
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_cuda": getattr(torch.version, "cuda", None),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "device_name_0": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
    except Exception as e:  # noqa: BLE001
        info["torch"] = {"error": str(e)}

    header = _run_text(["nvidia-smi"])
    query = _run_text(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    if header or query:
        ns: dict[str, Any] = {}
        if header:
            ns.update(_parse_nvidia_smi_header(header))
        if query:
            first_line = query.splitlines()[0].strip()
            ns.update(_parse_nvidia_smi_query_line(first_line))
        info["nvidia_smi"] = ns or {"raw": (header or "")[:500]}
    return info

