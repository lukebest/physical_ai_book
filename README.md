# 深入理解 Physical AI 系统：从物理约束到具身芯片与架构

[![Build](https://github.com/lukebest/physical_ai_book/actions/workflows/book-site.yml/badge.svg)](https://github.com/lukebest/physical_ai_book/actions/workflows/book-site.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

> **从物理约束推导具身系统设计** —— 面向具身智能与 Physical AI 零基础工程师和学习人员，系统剖析 Physical AI 工作负载、端侧芯片/系统架构取舍、系统协同与安全部署，以及仿真平台与硬件实验验证的开源书稿。

本书采用单源 Markdown 写作、量化下界先行、无 GPU 可复算的 Python 工具与自动化持续发布，把视野聚焦在**有物理边界、硬实时截止时间和严格功耗预算的具身智能系统**。

## 内容目录

| 层级 | 章 | 主题 | 核心量化问题 |
| --- | :--: | --- | --- |
| **序** | 0 | [前言](manuscripts/00-前言.md) | 为什么要从物理约束重新审视具身智能系统？ |
| **一、入门与负载认知** | 1 | [初识 Physical AI 系统](manuscripts/01-初识Physical-AI系统.md) | 一个 10–50 Hz 控制闭环需要多少算力、带宽、功耗与端到端延迟？ |
| | 2 | [感知、VLA 与 JEPA 世界模型](manuscripts/02-感知、VLA与JEPA世界模型.md) | 视觉编码、潜在空间预测与动作头各自的计算与状态足迹有何不同？ |
| | 3 | [具身工作负载与实时约束](manuscripts/03-具身工作负载与实时约束.md) | 多传感器融合、异步频率与硬实时截止时间如何塑造系统瓶颈？ |
| **二、端侧芯片与系统架构** | 4 | [边缘 NPU 与异构 SoC 架构](manuscripts/04-边缘NPU与异构SoC架构.md) | CPU、GPU、NPU、ISP 与 DSP 如何在 TOPS/W、面积和灵活度间取舍？ |
| | 5 | [存储层次与片上 SRAM 调度](manuscripts/05-存储层次与片上SRAM调度.md) | 权重常驻、潜在状态缓存与传感器 DMA 如何避免外部 DRAM 带宽墙？ |
| | 6 | [片上网络与系统互联](manuscripts/06-片上网络与系统互联.md) | 片上总线、NoC 拓扑、路由与 QoS 隔离如何决定多模态与快慢环并发下的带宽与尾延迟？ |
| | 7 | [片上与板级集体通信](manuscripts/07-片上与板级集体通信.md) | 多核/多芯片 AllReduce、Broadcast 与板级实时总线如何影响多模态与规划尾延迟？ |
| **三、系统协同与工程落地** | 8 | [端侧世界模型与规划协同设计](manuscripts/08-端侧世界模型与规划协同设计.md) | 如何在有限功耗下安排 JEPA 滚动预测、快慢双系统、动作分块与量化部署？ |
| | 9 | [端边云协同与安全可靠性](manuscripts/09-端边云协同与安全可靠性.md) | 哪些闭环必须留在本体、哪些可卸载边缘，如何做热节流、看门狗与安全降级？ |
| **四、仿真平台与硬件实验** | 10 | [Physical AI 仿真平台与物理引擎](manuscripts/10-Physical-AI仿真平台与物理引擎.md) | MuJoCo、Isaac Sim 与 Genesis 在接触动力学精度、并行吞吐与传感渲染上如何取舍？ |
| | 11 | [Sim-to-Real 与闭环验证流水线](manuscripts/11-Sim-to-Real与闭环验证流水线.md) | 如何通过域随机化、传感噪声建模与硬件在环（HIL）缩小仿真与真机的性能落差？ |
| | 12 | [硬件套件实验：从组装到真机闭环](manuscripts/12-硬件套件实验：从组装到真机闭环.md) | 在开源低成本机械臂（如 SO-ARM101 / LeRobot）与边缘节点上，如何完成标定、采数、部署及延迟与功耗实测？ |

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
