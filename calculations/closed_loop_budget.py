#!/usr/bin/env python3
"""Closed-loop resource budget calculator for Physical AI / JEPA embodied systems.

Pure Python 3.10+ standard library CLI. No GPU, external packages, or model
weights required. Models a typical dual-rate embodied stack:
  - Fast loop (control_hz): reactive action head / MPC-style policy reading
    cached latent state from the slow loop plus fresh proprioception.
  - Slow loop (planner_hz): multi-camera visual encoder + JEPA latent world
    model rollout / predictor producing compact latent tokens and KV/state.

Outputs a clean Markdown table ready to paste into Chapter 1.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_HARDWARE_PATH = Path(__file__).resolve().parent / "configs" / "hardware.json"


@dataclass(frozen=True)
class Workload:
    cameras: int = 3
    width: int = 640
    height: int = 480
    camera_fps: float = 30.0
    bytes_per_pixel: float = 2.0  # e.g., YUV422 / unpacked RGB565 / 12-bit RAW padded
    planner_hz: float = 10.0  # slow loop: encoder + JEPA latent rollout
    control_hz: float = 50.0  # fast loop: reactive policy / action head
    encoder_params_m: float = 300.0  # ViT-L-class vision encoder
    predictor_params_m: float = 200.0  # JEPA latent predictor
    policy_params_m: float = 50.0  # fast action head / diffusion-or-MLP policy
    rollout_steps: int = 4  # latent imagination steps per slow tick
    precision_bytes: float = 1.0  # 1.0 = INT8, 2.0 = FP16/BF16
    latent_tokens: int = 256
    latent_dim: int = 1024
    kv_history_ticks: int = 8  # retained latent frames for temporal context
    system_overhead_w: float = 5.0  # sensors + ISP + CPU housekeeping + PMIC loss


def load_presets(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return data["presets"]


def compute_budget(hw: dict[str, Any], wl: Workload) -> dict[str, Any]:
    # 1. Sensor ingress bandwidth (decimal GB/s = bytes / 1e9)
    sensor_bytes_per_s = (
        wl.cameras * wl.width * wl.height * wl.bytes_per_pixel * wl.camera_fps
    )
    sensor_bw_gbs = sensor_bytes_per_s / 1e9

    # 2. Parameter and state footprints (decimal GB)
    encoder_wt_gb = (wl.encoder_params_m * 1e6 * wl.precision_bytes) / 1e9
    predictor_wt_gb = (wl.predictor_params_m * 1e6 * wl.precision_bytes) / 1e9
    policy_wt_gb = (wl.policy_params_m * 1e6 * wl.precision_bytes) / 1e9
    total_wt_gb = encoder_wt_gb + predictor_wt_gb + policy_wt_gb

    # Latent state / KV cache footprint (FP16 activations by default for stability)
    act_bytes = 2.0
    one_tick_state_mb = (
        wl.latent_tokens * wl.latent_dim * act_bytes
    ) / 1e6
    kv_state_gb = (one_tick_state_mb * wl.kv_history_ticks * 2.0) / 1e3  # K+V or state+grad-free ctx

    # 3. Compute lower bound (dense MACs -> 2 * params * tokens/step)
    # Encoder processes camera patches once per planner tick.
    patch_tokens_per_cam = max(1, (wl.width // 16) * (wl.height // 16))
    encoder_tokens = wl.cameras * patch_tokens_per_cam
    # Approximate dense FLOPs: 2 * P * tokens for linear layers (ViT-L baseline).
    encoder_flops_per_tick = 2.0 * (wl.encoder_params_m * 1e6) * encoder_tokens
    # JEPA predictor rolls out `rollout_steps` over compact latent tokens.
    predictor_flops_per_tick = (
        2.0 * (wl.predictor_params_m * 1e6) * wl.latent_tokens * wl.rollout_steps
    )
    # Fast action head executes once per control tick over compact state tokens.
    policy_tokens = 32
    policy_flops_per_tick = 2.0 * (wl.policy_params_m * 1e6) * policy_tokens

    slow_flops_per_tick = encoder_flops_per_tick + predictor_flops_per_tick
    total_tflops_per_s = (
        slow_flops_per_tick * wl.planner_hz + policy_flops_per_tick * wl.control_hz
    ) / 1e12

    # 4. Peak hardware rates at chosen precision
    is_int8 = wl.precision_bytes <= 1.05
    peak_ops_ts = hw["int8_tops_dense"] if is_int8 else hw["fp16_tflops_dense"]
    eff_ops_ts = peak_ops_ts * hw["compute_efficiency"]
    peak_bw_gbs = hw["dram_bw_gbs"]
    eff_bw_gbs = peak_bw_gbs * hw["bw_efficiency"]

    # 5. Latency lower bounds (ms) for one slow-loop tick & one fast-loop tick
    # Slow tick deadline = 1000 / planner_hz; fast tick deadline = 1000 / control_hz.
    slow_compute_ms = (slow_flops_per_tick / (peak_ops_ts * 1e12)) * 1e3
    slow_bytes = encoder_wt_gb * 1e9 + predictor_wt_gb * 1e9 + kv_state_gb * 1e9 + (sensor_bytes_per_s / wl.camera_fps)
    slow_mem_ms = (slow_bytes / (peak_bw_gbs * 1e9)) * 1e3
    slow_bound_ms = max(slow_compute_ms, slow_mem_ms)
    slow_deadline_ms = 1000.0 / wl.planner_hz

    fast_compute_ms = (policy_flops_per_tick / (peak_ops_ts * 1e12)) * 1e3
    fast_bytes = policy_wt_gb * 1e9 + (one_tick_state_mb * 1e6)
    fast_mem_ms = (fast_bytes / (peak_bw_gbs * 1e9)) * 1e3
    fast_bound_ms = max(fast_compute_ms, fast_mem_ms)
    fast_deadline_ms = 1000.0 / wl.control_hz

    # Combined average DRAM bandwidth demand (GB/s)
    avg_dram_bw_gbs = (slow_bytes * wl.planner_hz + fast_bytes * wl.control_hz) / 1e9
    compute_util_pct = (total_tflops_per_s / eff_ops_ts) * 100.0
    bw_util_pct = (avg_dram_bw_gbs / eff_bw_gbs) * 100.0

    # 6. Power / TDP feasibility estimate
    # Simple dynamic power scaling proportional to utilization of compute & DRAM.
    dynamic_share = max(compute_util_pct, bw_util_pct) / 100.0
    soc_budget_w = max(1.0, hw["tdp_w"] - wl.system_overhead_w)
    est_power_w = wl.system_overhead_w + min(1.35, 0.30 + 0.70 * dynamic_share) * soc_budget_w
    power_margin_w = hw["tdp_w"] - est_power_w

    mem_ok = (total_wt_gb + kv_state_gb + 2.0) <= hw["memory_gb"]  # +2GB OS/runtime headroom
    slow_ok = slow_bound_ms <= slow_deadline_ms * 0.75
    fast_ok = fast_bound_ms <= fast_deadline_ms * 0.75
    power_ok = power_margin_w >= 0.0 and compute_util_pct <= 100.0 and bw_util_pct <= 100.0

    if mem_ok and slow_ok and fast_ok and power_ok:
        verdict = "PASS"
    elif not mem_ok:
        verdict = "OOM"
    elif not slow_ok or not fast_ok or compute_util_pct > 100.0 or bw_util_pct > 100.0:
        verdict = "BOTTLENECK"
    else:
        verdict = "TDP-TIGHT"

    return {
        "hardware": hw["name"],
        "sensor_bw_gbs": sensor_bw_gbs,
        "total_wt_gb": total_wt_gb,
        "kv_state_gb": kv_state_gb,
        "total_tflops_per_s": total_tflops_per_s,
        "avg_dram_bw_gbs": avg_dram_bw_gbs,
        "slow_compute_ms": slow_compute_ms,
        "slow_mem_ms": slow_mem_ms,
        "slow_deadline_ms": slow_deadline_ms,
        "fast_compute_ms": fast_compute_ms,
        "fast_mem_ms": fast_mem_ms,
        "fast_deadline_ms": fast_deadline_ms,
        "compute_util_pct": compute_util_pct,
        "bw_util_pct": bw_util_pct,
        "est_power_w": est_power_w,
        "tdp_w": hw["tdp_w"],
        "verdict": verdict,
    }


def format_markdown(results: list[dict[str, Any]], wl: Workload) -> str:
    prec = "INT8" if wl.precision_bytes <= 1.05 else "FP16"
    lines = [
        f"### 闭环资源预算（{wl.cameras} 摄 {wl.width}x{wl.height}@{wl.camera_fps:.0f}fps · "
        f"慢环 {wl.planner_hz:.0f}Hz / 快环 {wl.control_hz:.0f}Hz · {prec}）",
        "",
        "| 硬件预设 | 传感输入 | 权重+状态 | 需求算力 | 需求带宽 | 慢环计算/访存下界 | 快环计算/访存下界 | 有效利用率(算/带) | 估算功耗/TDP | 结论 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in results:
        wt_state = r["total_wt_gb"] + r["kv_state_gb"]
        slow_str = f"{r['slow_compute_ms']:.1f} / {r['slow_mem_ms']:.1f} ms"
        fast_str = f"{r['fast_compute_ms']:.2f} / {r['fast_mem_ms']:.2f} ms"
        util_str = f"{r['compute_util_pct']:.0f}% / {r['bw_util_pct']:.0f}%"
        pwr_str = f"{r['est_power_w']:.1f} / {r['tdp_w']:.0f} W"
        lines.append(
            f"| {r['hardware']} | {r['sensor_bw_gbs']:.2f} GB/s | {wt_state:.2f} GB | "
            f"{r['total_tflops_per_s']:.2f} TOPS | {r['avg_dram_bw_gbs']:.1f} GB/s | "
            f"{slow_str} | {fast_str} | {util_str} | {pwr_str} | `{r['verdict']}` |"
        )
    lines.extend(
        [
            "",
            f"> 注：慢环（视觉编码 {wl.encoder_params_m:.0f}M + JEPA 预测 {wl.predictor_params_m:.0f}M × "
            f"{wl.rollout_steps} 步）截止时间 {1000.0 / wl.planner_hz:.0f} ms；"
            f"快环（动作头 {wl.policy_params_m:.0f}M）截止时间 {1000.0 / wl.control_hz:.0f} ms。"
            "下界按峰值稠密算力与标称带宽计算，未计入算子启动、NoC 拥塞与热节流开销；"
            "利用率按硬件预设的 `compute_efficiency` / `bw_efficiency` 折算。",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Physical AI closed-loop resource budget calculator.")
    p.add_argument("--config", type=Path, default=DEFAULT_HARDWARE_PATH, help="Path to hardware.json")
    p.add_argument("--hardware", type=str, default=None, help="Filter to a single hardware preset id")
    p.add_argument("--list-hardware", action="store_true", help="List available hardware presets and exit")
    p.add_argument("--cameras", type=int, default=3)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--camera-fps", type=float, default=30.0)
    p.add_argument("--planner-hz", type=float, default=10.0)
    p.add_argument("--control-hz", type=float, default=50.0)
    p.add_argument("--precision", choices=["int8", "fp16"], default="int8")
    p.add_argument("--encoder-params-m", type=float, default=300.0)
    p.add_argument("--predictor-params-m", type=float, default=200.0)
    p.add_argument("--policy-params-m", type=float, default=50.0)
    p.add_argument("--rollout-steps", type=int, default=4)
    p.add_argument("--format", choices=["md", "json"], default="md")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    presets = load_presets(args.config)

    if args.list_hardware:
        for hw in presets:
            print(
                f"{hw['id']:<28} {hw['name']:<30} "
                f"{hw['memory_gb']:.0f}GB  {hw['dram_bw_gbs']:.1f}GB/s  "
                f"INT8:{hw['int8_tops_dense']:.1f}T  TDP:{hw['tdp_w']:.0f}W"
            )
        return 0

    if args.hardware:
        presets = [hw for hw in presets if hw["id"] == args.hardware]
        if not presets:
            raise SystemExit(f"Unknown hardware preset id: {args.hardware}")

    wl = Workload(
        cameras=args.cameras,
        width=args.width,
        height=args.height,
        camera_fps=args.camera_fps,
        planner_hz=args.planner_hz,
        control_hz=args.control_hz,
        encoder_params_m=args.encoder_params_m,
        predictor_params_m=args.predictor_params_m,
        policy_params_m=args.policy_params_m,
        rollout_steps=args.rollout_steps,
        precision_bytes=1.0 if args.precision == "int8" else 2.0,
    )

    results = [compute_budget(hw, wl) for hw in presets]
    if args.format == "json":
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        print(format_markdown(results, wl))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
