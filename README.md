# 深入理解 Physical AI 系统：从物理约束到具身芯片与架构

[![Build](https://github.com/lukebest/physical_ai_book/actions/workflows/book-site.yml/badge.svg)](https://github.com/lukebest/physical_ai_book/actions/workflows/book-site.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

> **从物理约束推导具身系统设计** —— 面向计算机体系结构、2.5D/3D NoC、边缘 NPU 与具身智能（VLA / JEPA 世界模型）的量化系统设计开源书稿。

本书借鉴 [《深入理解 AI Infra》](https://github.com/bojieli/ai-infra-book) 的工程化写作方法：单源 Markdown、量化下界先行、无 GPU 可复算的 Python 工具、自动化质检与持续发布。不同之处在于，本书把视野从云端 LLM 数据中心转向**有物理边界、硬实时截止时间和严格功耗预算的具身智能系统**。

## 全书追问的五个核心问题

贯穿全书的每一个架构权衡与算例推导，都反复追问五个问题：

1. **谁在等这一帧？** —— 传感、表征、预测、规划到控制执行闭环的硬实时截止时间（deadline）在哪里？
2. **每焦耳能算多少？** —— 在端侧 TDP、被动散热与电池续航约束下，有效算力与能效上限是多少？
3. **哪条链路先饱和？** —— 传感器 IO、片上网络（NoC）、2.5D/3D Die-to-Die、DRAM 与板级总线谁是瓶颈？
4. **多核/多芯粒如何同步？** —— 片上集体通信、屏障与状态一致性带来多少不可隐藏的尾延迟？
5. **模型失配或掉帧的物理代价是什么？** —— 确定性、尾延迟与安全降级如何决定系统可靠性边界？

## 内容目录

| 层级 | 章 | 主题 | 核心量化问题 |
| --- | :--: | --- | --- |
| **序** | 0 | [前言](manuscripts/00-前言.md) | 为什么要从物理约束重新审视具身智能系统？ |
| **一、问题与模型** | 1 | [初识 Physical AI 系统](manuscripts/01-初识Physical-AI系统.md) | 一个 10–50 Hz 控制闭环需要多少算力、带宽、功耗与端到端延迟？ |
| | 2 | [感知、VLA 与 JEPA 世界模型](manuscripts/02-感知、VLA与JEPA世界模型.md) | 视觉编码、潜在空间预测与动作头各自的计算与状态足迹有何不同？ |
| | 3 | [具身工作负载与实时约束](manuscripts/03-具身工作负载与实时约束.md) | 多传感器融合、异步频率与硬实时截止时间如何塑造系统瓶颈？ |
| **二、芯片与互联** | 4 | [边缘 NPU 与异构 SoC 架构](manuscripts/04-边缘NPU与异构SoC架构.md) | CPU、GPU、NPU、ISP 与 DSP 如何在 TOPS/W、面积和灵活度间取舍？ |
| | 5 | [2.5D/3D 芯粒与片上网络（NoC）](manuscripts/05-2.5D与3D芯粒及片上网络.md) | 拓扑、路由、虚通道、TSV 与 Die-to-Die 互联如何决定片上延迟与带宽？ |
| | 6 | [存储层次与片上 SRAM 调度](manuscripts/06-存储层次与片上SRAM调度.md) | 权重常驻、潜在状态缓存与传感器 DMA 如何避免外部 DRAM 带宽墙？ |
| | 7 | [片上与板级集体通信](manuscripts/07-片上与板级集体通信.md) | 多核/多芯粒 AllReduce、Broadcast 与同步原语如何影响多模态与规划延迟？ |
| **三、仿真与系统** | 8 | [SoC 与体系结构仿真方法论](manuscripts/08-SoC与体系结构仿真方法论.md) | 周期精确、事件驱动与 Trace 驱动仿真如何在精度和速度间取得平衡？ |
| | 9 | [物理仿真与 Sim-to-Real 流水线](manuscripts/09-物理仿真与Sim-to-Real流水线.md) | 仿真步长、渲染管线与硬件在环（HIL）如何协同验证系统瓶颈？ |
| | 10 | [编译器、算子融合与运行时调度](manuscripts/10-编译器、算子融合与运行时调度.md) | 静态图优化、量化、抢占与确定性内存分配如何压低尾延迟？ |
| **四、闭环与部署** | 11 | [端侧世界模型与规划协同设计](manuscripts/11-端侧世界模型与规划协同设计.md) | 如何在有限功耗下安排 JEPA 滚动预测、快慢双系统与动作分块？ |
| | 12 | [端边云协同与安全可靠性](manuscripts/12-端边云协同与安全可靠性.md) | 哪些闭环必须留在本体、哪些可卸载边缘，如何做热节流与降级保护？ |

## 本地预览与验证

**静态网站预览**（Python 3.10+）：

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements-docs.txt
mkdocs serve
```

浏览器打开 <http://127.0.0.1:8000> 即可预览（支持中英搜索、深浅色切换与 MathJax 3 公式渲染）。

**无依赖量化计算器与正文校验**：

```bash
# 运行正文检查（禁止 manuscripts/*.md 中出现裸 HTML 标签）
python3 scripts/check_no_html.py

# 使用默认双速率 JEPA 闭环配置对比全部边缘 SoC 预设（输出 Markdown 表格）
python3 calculations/closed_loop_budget.py

# 查看指定硬件预设列表与参数
python3 calculations/closed_loop_budget.py --list-hardware

# 自定义控制频率、传感器数量与视觉分辨率
python3 calculations/closed_loop_budget.py --hardware jetson-agx-orin-64gb --planner-hz 10 --control-hz 50 --cameras 4
```

## 仓库结构

| 目录 / 文件 | 用途 |
| --- | --- |
| `manuscripts/` | 前言、12 章 Markdown 正文（单一内容来源）及站点样式/脚本资源 |
| `calculations/` | 纯 Python 标准库闭环预算计算器与 `configs/hardware.json` 预设 |
| `scripts/` | CI 静态校验脚本（`check_no_html.py`） |
| `.github/workflows/` | GitHub Actions 自动校验、构建与 GitHub Pages 部署流水线 |
| `mkdocs.yml` | MkDocs Material 站点配置 |

## 许可

本项目原创正文与配套脚本采用 [Apache License 2.0](LICENSE) 许可。
