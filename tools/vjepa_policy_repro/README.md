# V-JEPA Policy 官方复现——队友执行指南（2026-11-30）

目标、机制、预注册协议见 `docs/IDvsCAPE_实验记录.md` §二十四（先读再动手）。
本目录是可在任意 Linux/WSL 机器复跑的全部辅助脚本，官方仓库源码零改动。

## 分工现状

| 环节 | 资源需求 | 状态（11-30） |
|---|---|---|
| RLDS 下载 | 磁盘 10GB + 网络 | 本机完成（队友可自跑，~30min） |
| RLDS→LeRobot 转换 | 纯 CPU + ~8GB RAM，~6h | **本机进行中，可分担** |
| T5 缓存构建 | 12GB 显存或大 RAM | 本机待转换后跑 |
| 训练（降配） | ≥12GB NVIDIA GPU | 本机 4070 冒烟后定档 |
| 评测 | GPU + robosuite | 待训练 |

## 环境搭建（一次性）

```bash
bash setup_env.sh          # conda env vjepa-policy: py3.10 + torch2.6.0+cu126 + 官方仓库 pip -e
pip install tensorflow-cpu tensorflow-datasets pytest   # 转换需要
# 官方仓库本体（注意：不能从 Windows 拷贝，行尾会变 CRLF 炸 launcher）：
git clone --branch release https://github.com/breez3young/VJEPA-Policy.git
cd VJEPA-Policy && python -m pytest tests/   # 应 17/17
```

## 数据线（下载→转换→对账）

```bash
bash dl_all.sh             # openvla/modified_libero_rlds -> data/rlds (~9.6GB, hf-mirror 可断点续传)
python convert_rlds_to_lerobot.py --rlds_dir data/rlds --out_dir data/libero_lerobot
```

对账标准（四目录、断点可续、`.conversion_done` 标记）：
- `libero_{10,goal,object,spatial}_no_noops_1.0.0_lerobot` 四目录
- episodes 总数 **1,693**（各套件见官方论文 1,693 replay-filtered demos）
- 每集 `videos/chunk-*/{image,wrist_image}/episode_*.mp4`（**必须是 mp4**，见下方坑 2）
- `meta/tasks.jsonl` 有指令文本（T5 缓存构建的 prompt 来源）

## 权重线

- encoder：`https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt`（5,151,198,524 B，下完对字节数）
- T5-XXL：`bash dl_t5.sh`（44.5GB，仅缓存构建用；构建脚本 `build_t5_cache_local.py` 用 bf16 编码+fp32 存盘，RAM>15GB 的机器可改用官方 CLI 精确版）

## 已踩平的坑（按出现顺序）

1. **CRLF 行尾**：官方仓库经 Windows 拷贝/git autocrlf checkout 后 `set -euo pipefail\r` 报 invalid option。必须在 Linux 内 clone，或全目录 `sed -i 's/\r$//'`。
2. **lerobot 0.3.x 语义变更**：features 声明 `dtype:"image"` 走 PNG 序列路径（外推 110GB 爆盘）；**要 mp4 视频必须显式 `dtype:"video"`**。openpi 旧脚本照抄必踩。
3. **lerobot 0.3.x API**：import 路径 `lerobot.datasets.lerobot_dataset`（非 `lerobot.common.datasets`）；`add_frame(frame, task=...)` 的 task 是独立参数。
4. **内存回收**：两个重活（下载+转换）并行会触发系统内存临界被杀——**串行跑**。转换单进程峰值 ~6GB RAM（TF 地板 ~5GB，不随时间涨）。

## 训练/评测启动

`local_train.sh smoke`（20 步冒烟，实测显存与吞吐）→ 按记录 §二十四.5 的降档原则定 full 参数。
任何对官方代码的改动必须单独记录于实验日志（零容忍条款）。
