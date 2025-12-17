from __future__ import annotations

import argparse
import json
from pathlib import Path


def _find_project_root(start: Path) -> Path | None:
    """
    从当前工作目录向上查找 mc-emerald-trainer 的仓库根目录（含 pyproject.toml）。
    这样即使从子目录运行 met，也能稳定定位 ./schems、./models、./data 等相对路径。
    """

    cur = start.resolve()
    for p in [cur] + list(cur.parents):
        # 1) 直接命中：当前目录就是项目根目录
        cfg = p / "pyproject.toml"
        if cfg.exists():
            try:
                text = cfg.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                text = ""
            if 'name = "mc_emerald_trainer"' in text or "name = 'mc_emerald_trainer'" in text:
                return p

        # 2) 兼容“从兄弟目录运行 met”的场景：例如在 monorepo 中从其它子项目目录执行
        sibling = p / "mc-emerald-trainer" / "pyproject.toml"
        if sibling.exists():
            try:
                text = sibling.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                text = ""
            if 'name = "mc_emerald_trainer"' in text or "name = 'mc_emerald_trainer'" in text:
                return sibling.parent
    return None


def _resolve_path_maybe_under_root(raw: str, project_root: Path | None) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.exists():
        return p
    if project_root is not None:
        cand = project_root / p
        return cand
    return p


def _auto_find_itemswapper_v2_dir(project_root: Path | None) -> Path | None:
    """
    尝试在 monorepo 中自动定位 ItemSwapper 的 palettes 根目录：
    `ItemSwapper/src/main/resources/resourcepacks/default/assets/itemswapper/itemgroups/v2`
    """

    if project_root is None:
        return None

    for base in [project_root] + list(project_root.parents):
        p = (
            base
            / "ItemSwapper"
            / "src"
            / "main"
            / "resources"
            / "resourcepacks"
            / "default"
            / "assets"
            / "itemswapper"
            / "itemgroups"
            / "v2"
        )
        if p.exists() and p.is_dir():
            return p
    return None


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="met", description="MC Emerald Trainer 命令行工具")
    sub = p.add_subparsers(dest="cmd", required=False)

    p.add_argument("--version", action="store_true", help="打印版本号并退出")

    si = sub.add_parser("system-info", help="打印 torch/CUDA/GPU 信息")
    si.add_argument("--json", action="store_true", help="以 JSON 格式输出")

    ex = sub.add_parser("expand-emerald-s", help="从 diamond 扩容生成 Emerald-S 初始模型目录")
    ex.add_argument("--diamond-model-dir", required=True, help="diamond 模型目录（包含 config.json + model.safetensors）")
    ex.add_argument("--output-dir", required=True, help="输出 Emerald-S 模型目录")
    ex.add_argument(
        "--init-strategy",
        default="copy_last",
        choices=["copy_last", "copy_first", "random"],
        help="新增层初始化策略：copy_last 更稳，random 更激进",
    )

    dl = sub.add_parser("download-model", help="从 Hugging Face 下载官方模型到本地目录")
    dl.add_argument(
        "--model-id",
        default="mmmfrieddough/minecraft-schematic-generator-diamond",
        help="默认下载 diamond（可改为 iron 等）",
    )
    dl.add_argument("--revision", default=None, help="可选：tag/commit")
    dl.add_argument("--dest", default="models", help="本地目录（默认: ./models）")

    ds = sub.add_parser("build-dataset", help="递归导入 .schem/.bp 并构建 HDF5 数据集")
    ds.add_argument("--model-dir", required=True, help="模型目录（包含 block_str_mapping 的 config.json）")
    ds.add_argument(
        "--input-dir",
        default="schems",
        help="数据根目录（会递归扫描 .schem/.bp，默认: ./schems）",
    )
    ds.add_argument("--output", required=True, help="输出 HDF5 路径")
    ds.add_argument("--dataset-name", default="custom", help="HDF5 内的数据集名")
    ds.add_argument(
        "--default-data-version",
        type=int,
        default=None,
        help="当输入文件缺少 DataVersion 时使用（Axiom/Craftpilot 使用的 int）",
    )
    ds.add_argument("--samples-per-file", type=int, default=32)
    ds.add_argument("--sample-size", type=int, default=15, help="训练样本 cube 边长（默认 15，即 15^3）")
    ds.add_argument("--min-non-air", type=int, default=30)
    ds.add_argument("--seed", type=int, default=0)
    ds.add_argument(
        "--augment-rotations",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="为每个采样 cube 生成 4 个 y 轴朝向版本（0/90/180/270°），会将样本数量×4",
    )
    ds.add_argument(
        "--rotation-oov-policy",
        default="error",
        choices=["error", "keep", "air", "unused_or_air"],
        help="旋转后方块状态不在基础模型 mapping 中时的处理策略（默认 error 保证语义严格正确）",
    )

    tr = sub.add_parser("train", help="训练 Emerald-S（或任意兼容目录结构的模型）并导出 exported_model")
    tr.add_argument("--base-model-dir", required=True, help="基础模型目录（expand 后的 emerald_s_base 或其它）")
    tr.add_argument("--dataset-hdf5", required=True, help="HDF5 数据集路径")
    tr.add_argument("--dataset-name", default="custom", help="HDF5 内的数据集名")
    tr.add_argument("--output-dir", required=True, help="输出目录（日志/ckpt/导出模型）")
    tr.add_argument("--epochs", type=int, default=1)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--num-workers", type=int, default=4)
    tr.add_argument("--grad-accum", type=int, default=1, help="梯度累积步数（用于控制显存）")
    tr.add_argument("--lr", type=float, default=1e-5)
    tr.add_argument("--weight-decay", type=float, default=0.01)
    tr.add_argument("--warmup-steps", type=int, default=0, help="学习率线性预热步数（0 表示不启用）")
    tr.add_argument("--grad-clip-val", type=float, default=0.0, help="梯度裁剪阈值（<=0 表示不启用）")
    tr.add_argument("--log-every-n-steps", type=int, default=10, help="Lightning 日志/回调写入频率（步）")
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    tr.add_argument(
        "--precision",
        default="auto",
        choices=["auto", "bf16", "16-mixed", "32"],
        help="A100 推荐 bf16；12GB 推理/训练可选 16-mixed",
    )
    tr.add_argument("--min-mask", type=int, default=8)
    tr.add_argument("--max-mask", type=int, default=64)
    tr.add_argument("--mask-allow-air", action="store_true", default=False, help="允许遮罩 air（不推荐）")

    tr.add_argument(
        "--layer-masks",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="启用逐层（阶段式）mask（X/Y/Z 三轴遍历）",
    )
    tr.add_argument(
        "--major-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="启用主要方块随机 mask（仅非空气中占比前 K）",
    )
    tr.add_argument(
        "--roof-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="启用 roof mask（仅上方是空气的方块）",
    )

    tr.add_argument("--rare-protect-n", type=int, default=3, help="cube 内出现次数 < N 的 token 绝不参与 mask")
    tr.add_argument("--layer-min-remaining-non-air", type=float, default=0.15)
    tr.add_argument("--layer-max-remaining-non-air", type=float, default=0.90)

    tr.add_argument("--major-topk", type=int, default=3)
    tr.add_argument("--major-min-mask", type=int, default=32)
    tr.add_argument("--major-max-mask", type=int, default=256)

    tr.add_argument("--roof-min-mask", type=int, default=32)
    tr.add_argument("--roof-max-mask", type=int, default=256)

    tr.add_argument(
        "--itemswapper-palettes-dir",
        default="auto",
        help="ItemSwapper palettes 根目录（v2）。默认 auto：尝试在 monorepo 中自动定位",
    )
    tr.add_argument("--palette-loss-weight", type=float, default=0.0, help="ItemSwapper palette embedding 拉近正则权重")
    tr.add_argument("--palette-pairs-per-step", type=int, default=128, help="每步采样多少对 token 做 palette 正则")
    return p


def app() -> None:
    args = _build_parser().parse_args()
    project_root = _find_project_root(Path.cwd())

    if args.version:
        from mc_emerald_trainer import __version__

        print(__version__)
        return

    if args.cmd == "system-info":
        from mc_emerald_trainer.system_info import get_system_info

        info = get_system_info()
        if args.json:
            print(json.dumps(info, ensure_ascii=False, indent=2))
        else:
            t = info.get("torch", {})
            ns = info.get("nvidia_smi") or {}
            print(f"torch: {t.get('version')}")
            print(f"torch.cuda.is_available: {t.get('cuda_available')}")
            print(f"torch.version.cuda: {t.get('torch_cuda')}")
            if ns:
                print(f"nvidia-smi: driver={ns.get('driver_version')} cuda={ns.get('cuda_version')}")
                print(f"gpu: {ns.get('gpu_name')} mem={ns.get('memory_used_mb')}/{ns.get('memory_total_mb')}MB")
        return

    if args.cmd == "expand-emerald-s":
        from mc_emerald_trainer.expand_emerald import expand_diamond_to_emerald_s

        out = expand_diamond_to_emerald_s(
            diamond_model_dir=Path(args.diamond_model_dir),
            output_dir=Path(args.output_dir),
            init_strategy=str(args.init_strategy),
        )
        print(f"完成: {out}")
        return

    if args.cmd == "download-model":
        from mc_emerald_trainer.hf_download import download_hf_model_snapshot

        dest_dir = _resolve_path_maybe_under_root(str(args.dest), project_root) / str(args.model_id).replace("/", "__")
        print(f"下载到: {dest_dir}")

        def _on_progress(p):
            suffix = f" ({p.current_file})" if p.current_file else ""
            print(f"[{p.downloaded_files}/{p.total_files}] {p.model_id}{suffix}")

        download_hf_model_snapshot(
            model_id=str(args.model_id),
            revision=args.revision,
            dest_dir=dest_dir,
            on_progress=_on_progress,
        )
        print(f"完成: {dest_dir}")
        return

    if args.cmd == "build-dataset":
        from mc_emerald_trainer.dataset.builder import BuildOptions, build_hdf5_dataset

        input_dir = _resolve_path_maybe_under_root(str(args.input_dir), project_root)
        if not input_dir.exists() or not input_dir.is_dir():
            raise SystemExit(f"input-dir 不存在或不是目录: {input_dir}")

        inputs = [p for p in input_dir.rglob("*") if p.suffix.lower() in {".schem", ".bp"}]
        inputs = sorted(inputs)
        if not inputs:
            raise SystemExit(f"未在目录中找到 .schem/.bp: {input_dir}")

        model_dir = _resolve_path_maybe_under_root(str(args.model_dir), project_root)
        output_path = _resolve_path_maybe_under_root(str(args.output), project_root)

        opts = BuildOptions(
            sample_size=int(args.sample_size),
            samples_per_file=int(args.samples_per_file),
            min_non_air_blocks=int(args.min_non_air),
            seed=int(args.seed),
            augment_rotations=bool(args.augment_rotations),
            rotation_oov_policy=str(args.rotation_oov_policy),
        )

        def _on_progress(p):
            suffix = f" ({p.current_file})" if p.current_file else ""
            print(f"[{p.processed_files}/{p.total_files}] build-dataset{suffix}")

        out = build_hdf5_dataset(
            input_paths=inputs,
            output_hdf5=output_path,
            model_dir=model_dir,
            dataset_name=str(args.dataset_name),
            options=opts,
            default_data_version=args.default_data_version,
            on_progress=_on_progress,
        )
        print(f"完成: {out}")
        return

    if args.cmd == "train":
        from mc_emerald_trainer.train.lightning_module import TrainOptions
        from mc_emerald_trainer.train.masker import MaskOptions
        from mc_emerald_trainer.train.run import run_train

        itemswapper_dir: str | None = None
        if float(args.palette_loss_weight) > 0:
            if str(args.itemswapper_palettes_dir).strip().lower() == "auto":
                auto = _auto_find_itemswapper_v2_dir(project_root)
                if auto is None:
                    raise SystemExit(
                        "palette_loss_weight>0 但未能自动定位 ItemSwapper palettes 目录；"
                        "请显式传入 --itemswapper-palettes-dir"
                    )
                itemswapper_dir = str(auto)
            else:
                itemswapper_dir = str(_resolve_path_maybe_under_root(str(args.itemswapper_palettes_dir), project_root))

        exported = run_train(
            base_model_dir=Path(args.base_model_dir),
            dataset_hdf5=Path(args.dataset_hdf5),
            dataset_name=str(args.dataset_name),
            output_dir=Path(args.output_dir),
            options=TrainOptions(
                learning_rate=float(args.lr),
                weight_decay=float(args.weight_decay),
                warmup_steps=int(args.warmup_steps),
                seed=int(args.seed),
                itemswapper_palettes_dir=itemswapper_dir,
                palette_loss_weight=float(args.palette_loss_weight),
                palette_pairs_per_step=int(args.palette_pairs_per_step),
                mask=MaskOptions(
                    enable_layer_masks=bool(args.layer_masks),
                    enable_major_mask=bool(args.major_mask),
                    enable_roof_mask=bool(args.roof_mask),
                    rare_protect_min_count=int(args.rare_protect_n),
                    layer_min_remaining_non_air_ratio=float(args.layer_min_remaining_non_air),
                    layer_max_remaining_non_air_ratio=float(args.layer_max_remaining_non_air),
                    major_topk=int(args.major_topk),
                    major_min_masked_blocks=int(args.major_min_mask),
                    major_max_masked_blocks=int(args.major_max_mask),
                    roof_min_masked_blocks=int(args.roof_min_mask),
                    roof_max_masked_blocks=int(args.roof_max_mask),
                    legacy_min_masked_blocks=int(args.min_mask),
                    legacy_max_masked_blocks=int(args.max_mask),
                    legacy_mask_only_non_air=(not bool(args.mask_allow_air)),
                ),
            ),
            max_epochs=int(args.epochs),
            batch_size=int(args.batch_size),
            num_workers=int(args.num_workers),
            grad_accum=int(args.grad_accum),
            device=str(args.device),
            precision=str(args.precision),
            log_every_n_steps=int(args.log_every_n_steps),
            gradient_clip_val=(None if float(args.grad_clip_val) <= 0 else float(args.grad_clip_val)),
        )
        print(f"导出完成: {exported}")
        return

    _build_parser().print_help()
