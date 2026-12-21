"""Minimal CLI entrypoint for mdit (export, generate, serve, bench)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from PIL import Image

from . import _native
from .export_weights import export_comfy_nvfp4
from .server import GenerateParams, Krea2RecipeService, build_krea2_request, create_server
from .tokenizer import Krea2Tokenizer


def _repo_models_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "models"


def _parse_lora_spec(spec: str, models_dir: Path) -> tuple[str, float]:
    # Support "path:strength" carefully on Windows where paths start with "C:\..."
    idx = spec.rfind(":")
    if idx > 1:
        path_str = spec[:idx]
        try:
            strength = float(spec[idx + 1 :])
        except ValueError:
            path_str, strength = spec, 1.0
    else:
        path_str, strength = spec, 1.0
    p = Path(path_str)
    if not p.is_file():
        cand = models_dir / "loras" / path_str
        if cand.is_file():
            p = cand
    if not p.is_file():
        raise FileNotFoundError(f"LoRA file not found: {path_str}")
    return str(p), strength


def _parse_comfy_workflow(workflow_path: Path, models_dir: Path) -> dict:
    with workflow_path.open("r", encoding="utf-8") as f:
        wf = json.load(f)
    nodes = wf.get("nodes", [])
    out: dict = {
        "prompt": "",
        "negative_prompt": "",
        "width": 3840,
        "height": 2160,
        "steps": 8,
        "cfg_scale": 1.0,
        "seed": 234882,
        "shift": 1.15,
        "loras": [],
        "dit": None,
        "vae": None,
        "text_encoder": None,
    }
    for node in sorted(nodes, key=lambda n: n.get("order", 0)):
        ntype = node.get("type", "")
        vals = node.get("widgets_values", [])
        named = node.get("widgets_values_named", {})
        if ntype == "UNETLoader":
            name = named.get("unet_name") or (vals[0] if vals else None)
            if name:
                out["dit"] = str(models_dir / "diffusion_models" / name)
        elif ntype == "VAELoader":
            name = named.get("vae_name") or (vals[0] if vals else None)
            if name:
                out["vae"] = str(models_dir / "vae" / name)
        elif ntype == "CLIPLoader":
            name = named.get("clip_name") or (vals[0] if vals else None)
            if name:
                cand = models_dir / "text_encoders" / name
                if cand.is_file():
                    out["text_encoder"] = str(cand)
                else:
                    nvfp4 = models_dir / "text_encoders" / "qwen3vl_4b_nvfp4.safetensors"
                    out["text_encoder"] = str(nvfp4)
        elif ntype == "CLIPTextEncode":
            text = named.get("text") or (vals[0] if vals else "")
            if text and not out["prompt"]:
                out["prompt"] = text
        elif ntype == "LoraLoader":
            lname = named.get("lora_name") or (vals[0] if vals else None)
            strength = float(named.get("strength_model", vals[1] if len(vals) > 1 else 1.0))
            if lname and strength != 0.0:
                lp = models_dir / "loras" / lname.replace("\\", "/")
                out["loras"].append((str(lp), strength))
        elif ntype in ("EmptySD3LatentImage", "EmptyLatentImage"):
            out["width"] = int(named.get("width", vals[0] if len(vals) > 0 else 3840))
            out["height"] = int(named.get("height", vals[1] if len(vals) > 1 else 2160))
        elif ntype == "KSampler":
            out["seed"] = int(named.get("seed", vals[0] if len(vals) > 0 else 234882))
            if "steps" in named:
                out["steps"] = int(named["steps"])
            elif len(vals) > 2:
                out["steps"] = int(vals[2])
            if "cfg" in named:
                out["cfg_scale"] = float(named["cfg"])
            elif len(vals) > 3:
                out["cfg_scale"] = float(vals[3])
    return out


def _resolve_recipe_models(args: argparse.Namespace) -> dict:
    models_dir = Path(args.models_dir) if args.models_dir else _repo_models_dir()
    cfg = {
        "prompt": "",
        "negative_prompt": "",
        "width": 3840,
        "height": 2160,
        "steps": 8,
        "cfg_scale": 1.0,
        "seed": 234882,
        "shift": 1.15,
        "loras": [],
        "dit": str(models_dir / "diffusion_models" / "krea2_turbo_nvfp4.safetensors"),
        "vae": str(models_dir / "vae" / "qwen_image_vae.safetensors"),
        "text_encoder": str(
            models_dir / "text_encoders" / "qwen3vl_4b_fp8_scaled.safetensors"
            if (models_dir / "text_encoders" / "qwen3vl_4b_fp8_scaled.safetensors").is_file()
            else models_dir / "text_encoders" / "qwen3vl_4b_nvfp4.safetensors"
        ),
    }
    if getattr(args, "workflow", None):
        wf_cfg = _parse_comfy_workflow(Path(args.workflow), models_dir)
        for k, v in wf_cfg.items():
            if v is not None and v != "":
                cfg[k] = v

    if getattr(args, "dit", None) is not None:
        cfg["dit"] = args.dit
    if getattr(args, "vae", None) is not None:
        cfg["vae"] = args.vae
    if getattr(args, "text_encoder", None) is not None:
        cfg["text_encoder"] = args.text_encoder
    if getattr(args, "lora", None):
        cfg["loras"] = [_parse_lora_spec(s, models_dir) for s in args.lora]
    if getattr(args, "no_loras", False):
        cfg["loras"] = []
    return cfg


def _cmd_export(args: argparse.Namespace) -> None:
    skip = () if args.keep_vision else ("model.visual.",)
    stats = export_comfy_nvfp4(
        Path(args.src),
        Path(args.dst),
        device_id=args.device,
        skip_prefixes=skip,
        keep_skipped=args.keep_vision,
    )
    print(
        f"Exported {stats.output} in {stats.wall_seconds:.2f}s: "
        f"{stats.source_bytes / 1e9:.2f} GB -> {stats.output_bytes / 1e9:.2f} GB "
        f"({stats.quantized_layers} NVFP4 layers, {stats.copied_tensors} copied, "
        f"SNR min={stats.min_snr_db:.2f} dB mean={stats.mean_snr_db:.2f} dB, "
        f"max_rel_l2={stats.max_rel_l2_err:.4f})"
    )


def _cmd_generate(args: argparse.Namespace) -> None:
    cfg = _resolve_recipe_models(args)
    if args.prompt is not None:
        cfg["prompt"] = args.prompt
    if args.negative_prompt is not None:
        cfg["negative_prompt"] = args.negative_prompt
    if args.width is not None:
        cfg["width"] = args.width
    if args.height is not None:
        cfg["height"] = args.height
    if args.steps is not None:
        cfg["steps"] = args.steps
    if args.cfg_scale is not None:
        cfg["cfg_scale"] = args.cfg_scale
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.shift is not None:
        cfg["shift"] = args.shift

    if not cfg["prompt"]:
        raise ValueError("Prompt is required (pass --prompt or --workflow).")

    params = GenerateParams(
        prompt=cfg["prompt"],
        negative_prompt=cfg["negative_prompt"],
        width=cfg["width"],
        height=cfg["height"],
        steps=cfg["steps"],
        cfg_scale=cfg["cfg_scale"],
        shift=cfg["shift"],
        seed=cfg["seed"],
        vae_tile_size=args.vae_tile_size,
        vae_tile_overlap=args.vae_tile_overlap,
        use_cuda_graph=not args.no_cuda_graph,
    )

    tok = Krea2Tokenizer()
    req, seed = build_krea2_request(tok, params)
    residency = "all_resident" if args.all_resident else "stage_partitioned"
    print(
        f"[mdit] recipe={args.recipe} {params.width}x{params.height} steps={params.steps} "
        f"cfg={params.cfg_scale} seed={seed} loras={len(cfg['loras'])} "
        f"cuda_graph={params.use_cuda_graph} residency={residency}",
        flush=True,
    )

    recipe = _native.Krea2T2I4KRecipe(
        device_id=args.device,
        qwen3vl_path=cfg["text_encoder"],
        dit_path=cfg["dit"],
        vae_path=cfg["vae"],
        loras=cfg["loras"],
        residency=residency,
    )

    def _log_progress(ev: dict) -> None:
        if ev["stage"] == "denoise":
            print(
                f"  step {ev['step']}/{ev['total_steps']} ({ev['step_ms']/1e3:.2f}s, "
                f"progress={ev['progress']*100:.0f}%)",
                flush=True,
            )

    res = recipe.generate(req, on_progress=_log_progress)

    t_save0 = time.perf_counter()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.frombytes("RGB", (res["width"], res["height"]), res["rgb_u8"])
    img.save(out_path, compress_level=args.png_compress)
    save_ms = (time.perf_counter() - t_save0) * 1000.0

    tm = res["timings"]
    print(
        f"[mdit] saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB)\n"
        f"  Stage 1 (Qwen3-VL): load={tm['load_text_ms']/1e3:.2f}s, encode={tm['encode_text_ms']:.1f}ms\n"
        f"  Stage 2 (Krea2DiT): load+lora={tm['load_dit_ms']/1e3:.2f}s, cond={tm['prepare_cond_ms']:.1f}ms, "
        f"graph_cap={tm['graph_capture_ms']:.1f}ms, denoise={tm['denoise_ms']/1e3:.2f}s "
        f"({tm['denoise_ms']/params.steps/1e3:.2f}s/it)\n"
        f"  Stage 3 (Wan2.1):   load={tm['load_vae_ms']/1e3:.2f}s, decode={tm['vae_decode_ms']/1e3:.2f}s\n"
        f"  PNG save:           {save_ms/1e3:.2f}s\n"
        f"  TOTAL (engine):     {tm['total_ms']/1e3:.2f}s  (with PNG: {(tm['total_ms']+save_ms)/1e3:.2f}s)"
    )


def _cmd_serve(args: argparse.Namespace) -> None:
    cfg = _resolve_recipe_models(args)
    output_dir = Path(args.output_dir) if args.output_dir else None
    print(
        f"[mdit-server] loading recipe={args.recipe} residency={args.residency} "
        f"loras={len(cfg['loras'])} on cuda:{args.device}...",
        flush=True,
    )
    service = Krea2RecipeService(
        device_id=args.device,
        qwen3vl_path=cfg["text_encoder"],
        dit_path=cfg["dit"],
        vae_path=cfg["vae"],
        loras=cfg["loras"],
        residency=args.residency,
        output_dir=output_dir,
    )
    httpd = create_server(service, host=args.host, port=args.port)
    print(
        f"[mdit-server] ready in {service.recipe.startup_load_ms/1e3:.2f}s — "
        f"listening on http://{args.host}:{args.port} "
        f"(POST /v1/generate SSE/JSON, GET /health, GET /v1/recipe)",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[mdit-server] shutting down...", flush=True)
    finally:
        httpd.server_close()


def _cmd_bench_gemm(args: argparse.Namespace) -> None:
    shapes = [
        ("wq / gate / wo", 32700, 6144, 6144),
        ("wk / wv (4:1 GQA)", 32700, 6144, 1536),
        ("mlp gate_up (2-chunk)", 16350, 6144, 32768),
        ("mlp down (2-chunk)", 16350, 16384, 6144),
    ]
    print(f"GPU SM{_native.query_device_arch(args.device)} NVFP4 GEMM benchmark (mode={args.mode}):")
    for label, m, k, n in shapes:
        res = _native.bench_nvfp4_gemm(
            device_id=args.device,
            rows=m,
            in_features=k,
            out_features=n,
            mode=args.mode,
            warmup=3,
            iters=10,
        )
        print(f"  {label:24s} [{m:5d} x {k:5d} -> {n:5d}]: {res['avg_ms']:7.3f} ms  ({res['tflops']:6.1f} TFLOPS)")


def _add_model_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--recipe", default="krea2/t2i_4k", choices=["krea2/t2i_4k"])
    p.add_argument("--workflow", help="Optional ComfyUI workflow JSON to load model/LoRA paths from")
    p.add_argument("--models-dir", help="Root models directory (default: <repo>/models)")
    p.add_argument("--dit", help="Override DiT .safetensors path")
    p.add_argument("--text-encoder", help="Override Qwen3-VL NVFP4 .safetensors path")
    p.add_argument("--vae", help="Override Wan2.1 VAE .safetensors path")
    p.add_argument("--lora", action="append", help="LoRA path[:strength] (repeatable)")
    p.add_argument("--no-loras", action="store_true", help="Disable all LoRAs")
    p.add_argument("--device", type=int, default=0)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mdit")
    sub = parser.add_subparsers(dest="command", required=True)

    p_exp = sub.add_parser("export", help="Convert BF16/FP8 SafeTensors to ComfyUI NVFP4")
    p_exp.add_argument("src", help="Input .safetensors path")
    p_exp.add_argument("dst", help="Output NVFP4 .safetensors path")
    p_exp.add_argument("--device", type=int, default=0)
    p_exp.add_argument("--keep-vision", action="store_true", help="Keep model.visual.* tensors")
    p_exp.set_defaults(func=_cmd_export)

    p_gen = sub.add_parser("generate", help="Run a one-shot inference request against a recipe")
    _add_model_args(p_gen)
    p_gen.add_argument("--prompt", help="Positive prompt")
    p_gen.add_argument("--negative-prompt", help="Negative prompt (used when --cfg-scale != 1.0)")
    p_gen.add_argument("--width", type=int)
    p_gen.add_argument("--height", type=int)
    p_gen.add_argument("--steps", type=int)
    p_gen.add_argument("--cfg-scale", type=float)
    p_gen.add_argument("--seed", type=int)
    p_gen.add_argument("--shift", type=float)
    p_gen.add_argument("--vae-tile-size", type=int, default=64)
    p_gen.add_argument("--vae-tile-overlap", type=int, default=8)
    p_gen.add_argument("--no-cuda-graph", action="store_true")
    p_gen.add_argument("--all-resident", action="store_true")
    p_gen.add_argument("--png-compress", type=int, default=1)
    p_gen.add_argument("-o", "--output", default="output/out.png")
    p_gen.set_defaults(func=_cmd_generate)

    p_srv = sub.add_parser("serve", help="Serve a resident recipe over HTTP JSON + SSE API")
    _add_model_args(p_srv)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8080)
    p_srv.add_argument(
        "--residency",
        choices=["dit_resident", "all_resident", "stage_partitioned"],
        default="dit_resident",
        help="VRAM residency policy (default: dit_resident keeps DiT+LoRAs+VAE resident)",
    )
    p_srv.add_argument("--output-dir", default="output", help="Directory for optional save_name outputs")
    p_srv.set_defaults(func=_cmd_serve)

    p_bg = sub.add_parser("bench-gemm", help="Benchmark SM120 NVFP4 GEMM on Krea2 4K shapes")
    p_bg.add_argument("--device", type=int, default=0)
    p_bg.add_argument("--mode", choices=["w4a4", "w4a8"], default="w4a4")
    p_bg.set_defaults(func=_cmd_bench_gemm)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
