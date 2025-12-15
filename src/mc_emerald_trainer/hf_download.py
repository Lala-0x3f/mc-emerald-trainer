from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable


@dataclasses.dataclass(frozen=True)
class DownloadProgress:
    model_id: str
    revision: str | None
    total_files: int
    downloaded_files: int
    current_file: str | None = None


class DownloadError(RuntimeError):
    pass


def download_hf_model_snapshot(
    *,
    model_id: str,
    revision: str | None,
    dest_dir: Path,
    on_progress: Callable[[DownloadProgress], None] | None = None,
) -> Path:
    """
    下载 Hugging Face 模型（仅拉取训练所需的关键文件）。
    """
    try:
        from huggingface_hub import hf_hub_download, list_repo_files
    except Exception as e:  # noqa: BLE001
        raise DownloadError("缺少 huggingface-hub 依赖，请安装: pip install -e \".[all]\"") from e

    dest_dir = Path(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    files = list_repo_files(model_id, revision=revision)
    # 训练/导出只需要 config + weights（加上 README/.gitattributes 便于追溯）
    allow = {"config.json", "model.safetensors", "README.md", ".gitattributes"}
    selected = [f for f in files if f in allow]
    if not selected:
        raise DownloadError(f"未找到可下载的关键文件（{model_id}）")

    total = len(selected)
    done = 0
    if on_progress:
        on_progress(
            DownloadProgress(
                model_id=model_id,
                revision=revision,
                total_files=total,
                downloaded_files=done,
                current_file=None,
            )
        )

    for f in selected:
        if on_progress:
            on_progress(
                DownloadProgress(
                    model_id=model_id,
                    revision=revision,
                    total_files=total,
                    downloaded_files=done,
                    current_file=f,
                )
            )
        hf_hub_download(
            repo_id=model_id,
            revision=revision,
            filename=f,
            local_dir=str(dest_dir),
            local_dir_use_symlinks=False,
        )
        done += 1
        if on_progress:
            on_progress(
                DownloadProgress(
                    model_id=model_id,
                    revision=revision,
                    total_files=total,
                    downloaded_files=done,
                    current_file=f,
                )
            )

    return dest_dir

