#!/usr/bin/env python3
"""Model footprint and Roofline calculator for Chapter 2 of Physical AI Book.

Pure Python 3.10+ standard library CLI. No GPU, external packages, or model
weights required. Quantifies and compares the four core model components in
Chapter 2 on the shared hardware presets from `configs/hardware.json`:
  1. Perception backbones: ViT-L (independent vs. joint attention), ViT-B,
     ConvNeXt-Base, and 3D Point Cloud encoder.
  2. VLA autoregressive decoding (7B INT8 / INT4) vs. JEPA latent world model
     vs. pixel/video-latent world model.
  3. JEPA parallel trajectory rollout (MPC/CEM with M candidate trajectories).
  4. Diffusion / Flow Matching Action Chunking heads and denoising amortization.

Outputs clean Markdown tables ready to verify against Chapter 2.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

DEFAULT_HARDWARE_PATH = Path(__file__).resolve().parent / "configs" / "hardware.json"


def load_hardware(path: Path, hw_id: str) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    for preset in data["presets"]:
        if preset["id"] == hw_id:
            return preset
    available = ", ".join(p["id"] for p in data["presets"])
    raise ValueError(f"Unknown hardware id {hw_id!r}. Available: {available}")


def calc_vit_stats(
    name: str,
    layers: int,
    dim: int,
    heads: int,
    patch_size: int,
    cameras: int,
    width: int,
    height: int,
    joint_attention: bool,
) -> dict[str, Any]:
    """Compute exact linear + self-attention FLOPs and attention matrix peak MB."""
    params_m = (12.0 * layers * dim * dim) / 1e6
    tokens_per_cam = (width // patch_size) * (height // patch_size)
    total_tokens = cameras * tokens_per_cam
    linear_tops = (2.0 * (params_m * 1e6) * total_tokens) / 1e12

    if joint_attention:
        attn_tops = (4.0 * layers * (total_tokens ** 2) * dim) / 1e12
        attn_mat_mb = (heads * (total_tokens ** 2) * 2.0) / 1e6  # FP16 single layer
        mode = "多摄联合注意力"
    else:
        attn_tops = (cameras * 4.0 * layers * (tokens_per_cam ** 2) * dim) / 1e12
        attn_mat_mb = (heads * (tokens_per_cam ** 2) * 2.0) / 1e6  # FP16 single cam/layer
        mode = "单摄独立编码"

    total_tops = linear_tops + attn_tops
    attn_share_pct = (attn_tops / total_tops) * 100.0
    return {
        "name": f"{name} ({mode})",
        "params_m": params_m,
        "tokens": total_tokens,
        "linear_tops": linear_tops,
        "attn_tops": attn_tops,
        "total_tops": total_tops,
        "attn_share_pct": attn_share_pct,
        "attn_mat_mb": attn_mat_mb,
    }


def calc_convnext_base_stats(cameras: int, width: int, height: int) -> dict[str, Any]:
    """ConvNeXt-Base (89M) linear-scaling FLOPs from 224x224 reference (15.4 GFLOPs -> 30.8 GOps)."""
    # Standard ConvNeXt-Base is ~15.4 GMACs (= 30.8 GOps) at 224x224.
    ref_pixels = 224.0 * 224.0
    scale = (width * height) / ref_pixels
    per_cam_tops = (30.8e9 * scale) / 1e12
    total_tops = cameras * per_cam_tops
    # Stage-1 peak feature map (stride 4, 128 channels, FP16) per camera
    peak_act_mb = ((width // 4) * (height // 4) * 128 * 2.0) / 1e6
    return {
        "name": "ConvNeXt-Base (纯卷积)",
        "params_m": 89.0,
        "tokens": cameras * (width // 32) * (height // 32),  # final stage spatial grid
        "linear_tops": total_tops,
        "attn_tops": 0.0,
        "total_tops": total_tops,
        "attn_share_pct": 0.0,
        "attn_mat_mb": peak_act_mb,
    }


def calc_pointcloud_stats(num_points: int = 4096) -> dict[str, Any]:
    """Compact 3D PointNet++/DP3-style encoder (2M params) over cropped workspace points."""
    # Lightweight MLP/PointNet++ encoder: ~2M params, ~2.5 GOps for 4096 points
    scale = num_points / 4096.0
    total_tops = (2.5e9 * scale) / 1e12
    # Intermediate point features + kNN index buffer (4096 x 64 neighbors x 4B + features)
    peak_act_mb = (num_points * 256 * 2.0 + num_points * 32 * 4.0) / 1e6
    return {
        "name": f"3D 点云编码器 ({num_points} 点)",
        "params_m": 2.0,
        "tokens": num_points,
        "linear_tops": total_tops,
        "attn_tops": 0.0,
        "total_tops": total_tops,
        "attn_share_pct": 0.0,
        "attn_mat_mb": peak_act_mb,
    }


def calc_vla_decode(
    hw: dict[str, Any],
    params_b: float,
    weight_bytes: float,
    prefill_tokens: int,
    decode_tokens: int,
) -> dict[str, Any]:
    """Roofline estimate for an autoregressive VLA (prefill + token-by-token decode)."""
    wt_gb = (params_b * 1e9 * weight_bytes) / 1e9
    peak_tops = hw["int8_tops_dense"] if weight_bytes <= 1.05 else hw["fp16_tflops_dense"]
    eff_tops = peak_tops * hw["compute_efficiency"]
    peak_bw = hw["dram_bw_gbs"]
    eff_bw = peak_bw * hw["bw_efficiency"]

    # Prefill (compute-bound)
    prefill_tops = (2.0 * params_b * 1e9 * prefill_tokens) / 1e12
    prefill_ideal_ms = max((prefill_tops / peak_tops) * 1e3, (wt_gb / peak_bw) * 1e3)
    prefill_eff_ms = max((prefill_tops / eff_tops) * 1e3, (wt_gb / eff_bw) * 1e3)

    # Decode per token (severely memory-bound at batch=1)
    decode_ops_per_tok = 2.0 * params_b * 1e9
    ai_decode = decode_ops_per_tok / (wt_gb * 1e9)  # Ops/Byte
    tok_ideal_ms = max((decode_ops_per_tok / (peak_tops * 1e12)) * 1e3, (wt_gb / peak_bw) * 1e3)
    tok_eff_ms = max((decode_ops_per_tok / (eff_tops * 1e12)) * 1e3, (wt_gb / eff_bw) * 1e3)

    decode_total_ideal_ms = tok_ideal_ms * decode_tokens
    decode_total_eff_ms = tok_eff_ms * decode_tokens
    total_ideal_ms = prefill_ideal_ms + decode_total_ideal_ms
    total_eff_ms = prefill_eff_ms + decode_total_eff_ms
    max_hz = 1000.0 / total_eff_ms

    return {
        "wt_gb": wt_gb,
        "prefill_tops": prefill_tops,
        "prefill_ideal_ms": prefill_ideal_ms,
        "prefill_eff_ms": prefill_eff_ms,
        "ai_decode": ai_decode,
        "tok_ideal_ms": tok_ideal_ms,
        "tok_eff_ms": tok_eff_ms,
        "decode_total_eff_ms": decode_total_eff_ms,
        "total_ideal_ms": total_ideal_ms,
        "total_eff_ms": total_eff_ms,
        "max_hz": max_hz,
    }


def calc_world_model_comparison(
    hw: dict[str, Any],
    cameras: int,
    width: int,
    height: int,
    rollout_steps: int,
    mpc_trajectories: int = 1,
) -> list[dict[str, Any]]:
    """Compare JEPA latent rollout vs. Pixel/VAE-latent video world model."""
    eff_tops = hw["int8_tops_dense"] * hw["compute_efficiency"]
    eff_bw = hw["dram_bw_gbs"] * hw["bw_efficiency"]

    rows = []
    # 1. JEPA Latent Predictor (200M, 256 latent tokens, d=1024, L=12, INT8)
    for m_traj in (1, mpc_trajectories) if mpc_trajectories > 1 else (1, 16):
        tokens_per_step = 256 * m_traj
        lin_tops = (2.0 * 200e6 * tokens_per_step * rollout_steps) / 1e12
        attn_tops = (m_traj * 4.0 * 12 * (256 ** 2) * 1024 * rollout_steps) / 1e12
        total_tops = lin_tops + attn_tops
        state_mb = (256 * 1024 * 2.0 * m_traj) / 1e6  # active step FP16
        # Weights (200 MB) read once per step (shared across m_traj trajectories!)
        bytes_gb = ((200e6 + state_mb * 1e6) * rollout_steps) / 1e9
        ai = (total_tops * 1e12) / (bytes_gb * 1e9)
        eff_ms = max((total_tops / eff_tops) * 1e3, (bytes_gb / eff_bw) * 1e3)
        rows.append(
            {
                "name": f"JEPA 潜在预测器 (200M, M={m_traj} 轨)",
                "tokens_step": tokens_per_step,
                "steps": rollout_steps,
                "total_tops": total_tops,
                "state_mb": state_mb,
                "ai": ai,
                "eff_ms": eff_ms,
            }
        )

    # 2. Pixel/VAE-Latent Video World Model (600M DiT, 8x spatial VAE -> 80x60=4800 tok/cam, 10 denoise steps)
    vae_tokens_per_step = cameras * (width // 8) * (height // 8)
    denoise_steps = 10
    dit_params = 600e6
    dit_lin_tops = (2.0 * dit_params * vae_tokens_per_step * rollout_steps * denoise_steps) / 1e12
    # Plus lightweight VAE decoder per generated frame (~0.15 TOps/cam/frame)
    vae_dec_tops = 0.15 * cameras * rollout_steps
    vid_total_tops = dit_lin_tops + vae_dec_tops
    vid_state_mb = (vae_tokens_per_step * 1024 * 2.0) / 1e6
    vid_bytes_gb = ((dit_params * 1.0 * denoise_steps + vid_state_mb * 1e6 * rollout_steps)) / 1e9
    vid_ai = (vid_total_tops * 1e12) / (vid_bytes_gb * 1e9)
    vid_eff_ms = max((vid_total_tops / eff_tops) * 1e3, (vid_bytes_gb / eff_bw) * 1e3)
    rows.append(
        {
            "name": f"视频扩散世界模型 (600M DiT, {denoise_steps} 步去噪)",
            "tokens_step": vae_tokens_per_step,
            "steps": rollout_steps,
            "total_tops": vid_total_tops,
            "state_mb": vid_state_mb,
            "ai": vid_ai,
            "eff_ms": vid_eff_ms,
        }
    )
    return rows


def calc_action_chunking(
    hw: dict[str, Any],
    policy_params_m: float,
    control_hz: float,
    chunk_horizon: int,
    exec_steps: int,
    denoise_steps: int,
    cond_tokens: int = 32,
) -> dict[str, Any]:
    """Quantify Diffusion / Flow Matching Action Chunking cost and SRAM vs DRAM impact."""
    eff_tops = hw["int8_tops_dense"] * hw["compute_efficiency"]
    eff_bw = hw["dram_bw_gbs"] * hw["bw_efficiency"]
    wt_mb = policy_params_m * 1.0  # INT8

    # Tokens processed per denoising step: chunk_horizon action tokens + conditioning cross-attn tokens
    tokens_per_denoise = chunk_horizon + cond_tokens
    tops_per_chunk = (2.0 * (policy_params_m * 1e6) * tokens_per_denoise * denoise_steps) / 1e12

    # DRAM bytes if weights do NOT fit in SRAM vs. if weights stay resident in SRAM
    dram_gb_no_sram = (wt_mb * 1e6 * denoise_steps) / 1e9
    # Conditioning + chunk activations only (~0.52 MB)
    dram_gb_sram = 0.524e6 / 1e9

    replan_hz = control_hz / exec_steps
    deadline_ms = 1000.0 / replan_hz

    comp_eff_ms = (tops_per_chunk / eff_tops) * 1e3
    mem_eff_no_sram_ms = (dram_gb_no_sram / eff_bw) * 1e3
    mem_eff_sram_ms = (dram_gb_sram / eff_bw) * 1e3

    chunk_eff_no_sram_ms = max(comp_eff_ms, mem_eff_no_sram_ms)
    chunk_eff_sram_ms = max(comp_eff_ms, mem_eff_sram_ms)
    avg_bw_no_sram = dram_gb_no_sram * replan_hz
    avg_tops = tops_per_chunk * replan_hz

    return {
        "denoise_steps": denoise_steps,
        "chunk_horizon": chunk_horizon,
        "exec_steps": exec_steps,
        "replan_hz": replan_hz,
        "deadline_ms": deadline_ms,
        "tops_per_chunk": tops_per_chunk,
        "avg_tops": avg_tops,
        "avg_bw_no_sram": avg_bw_no_sram,
        "comp_eff_ms": comp_eff_ms,
        "mem_eff_no_sram_ms": mem_eff_no_sram_ms,
        "chunk_eff_no_sram_ms": chunk_eff_no_sram_ms,
        "chunk_eff_sram_ms": chunk_eff_sram_ms,
        "fits_sram": wt_mb <= hw["sram_mb"],
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Chapter 2 model footprint & Roofline calculator.")
    p.add_argument("--config", type=Path, default=DEFAULT_HARDWARE_PATH)
    p.add_argument("--hardware", type=str, default="jetson-agx-orin-64gb")
    p.add_argument("--cameras", type=int, default=3)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--rollout-steps", type=int, default=4)
    p.add_argument("--mpc-trajectories", type=int, default=16)
    p.add_argument("--control-hz", type=float, default=50.0)
    args = p.parse_args()

    hw = load_hardware(args.config, args.hardware)

    print(f"# 第 2 章模型计算与状态足迹速算（目标硬件：{hw['name']}）\n")

    # Table 1: Perception backbones
    print(f"## 1. 感知主干对比（{args.cameras} 摄 {args.width}x{args.height}，单慢拍）\n")
    print("| 感知主干 | 参数量 | Token/点数 | 线性层算力 | 注意力二次项 | 总算力 | 注意力占比 | 峰值激活/注意力矩阵 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    enc_rows = [
        calc_vit_stats("ViT-L/16", 24, 1024, 16, 16, args.cameras, args.width, args.height, False),
        calc_vit_stats("ViT-L/16", 24, 1024, 16, 16, args.cameras, args.width, args.height, True),
        calc_vit_stats("ViT-B/16", 12, 768, 12, 16, args.cameras, args.width, args.height, False),
        calc_convnext_base_stats(args.cameras, args.width, args.height),
        calc_pointcloud_stats(4096),
    ]
    for r in enc_rows:
        print(
            f"| {r['name']} | {r['params_m']:.0f} M | {r['tokens']:,} | "
            f"{r['linear_tops']:.3f} TOps | {r['attn_tops']:.3f} TOps | "
            f"{r['total_tops']:.3f} TOps | {r['attn_share_pct']:.1f}% | {r['attn_mat_mb']:.1f} MB |"
        )

    # Table 2: VLA autoregressive decode bottleneck
    print(f"\n## 2. 7B VLA 自回归动作解码瓶颈（768 视觉 + 32 文本 token，解码 7 维动作）\n")
    print("| 量化精度 | 权重体积 | Prefill 算力 | Prefill 有效耗时 | Decode 计算强度 | 单 Token 有效耗时 | 7 维动作 Decode 耗时 | 端到端有效延迟 | 理论上限频率 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for label, wb in (("INT8 (1 B/参数)", 1.0), ("INT4 (0.5 B/参数)", 0.5)):
        v = calc_vla_decode(hw, 7.0, wb, 800, 7)
        print(
            f"| {label} | {v['wt_gb']:.1f} GB | {v['prefill_tops']:.1f} TOps | "
            f"{v['prefill_eff_ms']:.1f} ms | {v['ai_decode']:.1f} Ops/B | "
            f"{v['tok_eff_ms']:.1f} ms | {v['decode_total_eff_ms']:.1f} ms | "
            f"{v['total_eff_ms']:.1f} ms | {v['max_hz']:.2f} Hz |"
        )

    # Table 3: JEPA vs Pixel/Video World Model
    print(f"\n## 3. JEPA 潜在世界模型 vs. 视频扩散世界模型（推演 {args.rollout_steps} 步）\n")
    print("| 世界模型路线 | 单步 Token 数 | 推演步数 | 总计算量 | 活跃状态 | 计算强度 | 目标硬件有效耗时 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in calc_world_model_comparison(
        hw, args.cameras, args.width, args.height, args.rollout_steps, args.mpc_trajectories
    ):
        print(
            f"| {r['name']} | {r['tokens_step']:,} | {r['steps']} | "
            f"{r['total_tops']:.2f} TOps | {r['state_mb']:.2f} MB | "
            f"{r['ai']:.0f} Ops/B | {r['eff_ms']:.1f} ms |"
        )

    # Table 4: Action Chunking & Denoising
    print(f"\n## 4. 扩散策略 / Flow Matching 与动作分块（50M 动作头，{args.control_hz:.0f} Hz 控制）\n")
    print("| 策略配置 (去噪 K / 分块 H / 执行 E) | 重规划频率 | 重规划周期 | 单块算力 | 均摊算力 | 无 SRAM 均摊带宽 | 无 SRAM 有效耗时 | SRAM 常驻有效耗时 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    configs = [
        ("DDPM 逐拍 (K=50, H=1, E=1)", 1, 1, 50),
        ("DDIM 分块 (K=16, H=16, E=8)", 16, 8, 16),
        ("Flow Matching 分块 (K=8, H=16, E=8)", 16, 8, 8),
        ("Flow Matching 高频重规划 (K=4, H=16, E=2)", 16, 2, 4),
    ]
    for label, h, e, k in configs:
        c = calc_action_chunking(hw, 50.0, args.control_hz, h, e, k)
        print(
            f"| {label} | {c['replan_hz']:.2f} Hz | {c['deadline_ms']:.1f} ms | "
            f"{c['tops_per_chunk']:.3f} TOps | {c['avg_tops']:.2f} TOPS | "
            f"{c['avg_bw_no_sram']:.2f} GB/s | {c['chunk_eff_no_sram_ms']:.2f} ms | "
            f"{c['chunk_eff_sram_ms']:.2f} ms |"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
