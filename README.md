# 深入理解 Physical AI 系统：从物理约束到具身芯片与架构

[![Build](https://github.com/lukebest/physical_ai_book/actions/workflows/book-site.yml/badge.svg)](https://github.com/lukebest/physical_ai_book/actions/workflows/book-site.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

> **从物理约束推导具身系统设计** —— 面向具身智能与 Physical AI 零基础工程师和学习人员，系统剖析 Physical AI 工作负载、仿真与硬件实验验证、端侧芯片/系统架构取舍与安全部署的开源书稿。

本书采用单源 Markdown 写作、量化下界先行、无 GPU 可复算的 Python 工具与自动化持续发布，把视野聚焦在**有物理边界、硬实时截止时间和严格功耗预算的具身智能系统**。

## 全书追问的五个核心问题

贯穿全书的每一个架构权衡、实验设计与算例推导，都反复回到五个物理世界里的硬问题：

1. **控制周期留给了计算多少时间？** —— 从传感器曝光、推理到电机下发指令，快环与慢环的硬实时截止时间在哪里，多大的抖动会让动作失稳？
2. **受限于功耗与散热，本体能持续输出多少有效算力？** —— 脱离了机房供电与风冷，电池容量、被动散热和 TDP 上限决定了哪些模型能长期稳态跑在本体上？
3. **数据搬运会在哪一跳撞墙？** —— 多路视觉与高频传感流从 ISP、DMA、片上 SRAM 到 LPDDR 与板级总线，真正的瓶颈往往在带宽和内存访问，而不是标称算力峰值。
4. **仿真里的表现，怎样才能在真机上复现？** —— 物理引擎的近似、传感噪声、执行器延迟和真实世界的接触动力学，决定了 Sim-to-Real 的差距有多大，以及该用什么闭环实验去验证它。
5. **掉帧、模型失配或硬件过热时，系统如何安全收场？** —— 物理动作一旦发出就无法撤回，确定性调度、状态降级、看门狗与最小安全状态（MRC）共同划定了机器人的可靠性底线。

## 内容目录

| 层级 | 章 | 主题 | 核心量化问题 |
| --- | :--: | --- | --- |
| **序** | 0 | [前言](manuscripts/00-前言.md) | 为什么要从物理约束重新审视具身智能系统？ |
| **一、入门与负载认知** | 1 | [初识 Physical AI 系统](manuscripts/01-初识Physical-AI系统.md) | 一个 10–50 Hz 控制闭环需要多少算力、带宽、功耗与端到端延迟？ |
| | 2 | [感知、VLA 与 JEPA 世界模型](manuscripts/02-感知、VLA与JEPA世界模型.md) | 视觉编码、潜在空间预测与动作头各自的计算与状态足迹有何不同？ |
| | 3 | [具身工作负载与实时约束](manuscripts/03-具身工作负载与实时约束.md) | 多传感器融合、异步频率与硬实时截止时间如何塑造系统瓶颈？ |
| **二、仿真平台与实验验证** | 4 | [Physical AI 仿真平台与物理引擎](manuscripts/04-Physical-AI仿真平台与物理引擎.md) | MuJoCo、Isaac Sim 与 Genesis 在接触动力学精度、并行吞吐与传感渲染上如何取舍？ |
| | 5 | [Sim-to-Real 与闭环验证流水线](manuscripts/05-Sim-to-Real与闭环验证流水线.md) | 如何通过域随机化、传感噪声建模与硬件在环（HIL）缩小仿真与真机的性能落差？ |
| | 6 | [硬件套件实验：从组装到真机闭环](manuscripts/06-硬件套件实验：从组装到真机闭环.md) | 在开源低成本机械臂（如 SO-ARM101 / LeRobot）与边缘节点上，如何完成标定、采数、部署及延迟与功耗实测？ |
| **三、端侧芯片与系统架构** | 7 | [边缘 NPU 与异构 SoC 架构](manuscripts/07-边缘NPU与异构SoC架构.md) | CPU、GPU、NPU、ISP 与 DSP 如何在 TOPS/W、面积和灵活度间取舍？ |
| | 8 | [存储层次与片上 SRAM 调度](manuscripts/08-存储层次与片上SRAM调度.md) | 权重常驻、潜在状态缓存与传感器 DMA 如何避免外部 DRAM 带宽墙？ |
| | 9 | [片上网络与系统互联](manuscripts/09-片上网络与系统互联.md) | 片上总线、NoC 拓扑、路由与 QoS 隔离如何决定多模态与快慢环并发下的带宽与尾延迟？ |
| | 10 | [片上与板级集体通信](manuscripts/10-片上与板级集体通信.md) | 多核/多芯片 AllReduce、Broadcast 与板级实时总线如何影响多模态与规划尾延迟？ |
| **四、系统协同与工程落地** | 11 | [端侧世界模型与规划协同设计](manuscripts/11-端侧世界模型与规划协同设计.md) | 如何在有限功耗下安排 JEPA 滚动预测、快慢双系统、动作分块与量化部署？ |
| | 12 | [端边云协同与安全可靠性](manuscripts/12-端边云协同与安全可靠性.md) | 哪些闭环必须留在本体、哪些可卸载边缘，如何做热节流、看门狗与安全降级？ |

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
