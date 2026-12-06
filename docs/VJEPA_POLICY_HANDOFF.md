# 给协作者使用已训练的 V-JEPA Policy

适用对象：2026-12-03 完成的 From Scratch checkpoint。训练及评测记录分别见 [远端运行记录](VJEPA_POLICY_REMOTE_RUN.md) 和 [完整 LIBERO 评测](../results/vjepa_policy_eval_20261206/README.md)。

## 可用方式

1. **协作者能挂载同一个中卫二区共享盘**：直接访问 `/root/shared-nvme/vjepa_policy/`，先按下方清单核验文件。无需重新下载权重。是否能看到同一挂载，必须在协作者实例上用 `df -h /root/shared-nvme` 和 `ls` 实测；同站点或同平台本身不足以保证权限。
2. **不能访问同一共享盘**：传递下表四项以及 `manifests/vjepa_policy_delivery.sha256`。当前清华云盘分享目录已有视觉编码器，但**尚未证实包含最终 policy checkpoint、匹配的统计文件和 T5 缓存**；它们需要先上传到协作者可访问的存储，或用双方账户允许的传输方式复制。检查点和编码器不要放入普通 Git 仓库。

| 必需资产 | 原实例路径（相对 `/root/shared-nvme/vjepa_policy`） | 规模/身份 |
|---|---|---|
| 训练后 policy 权重 | `runs/full_4gpu_seed7_20261202T015921Z/checkpoint_step021360.pt` | 约 2.3 GB；SHA-256 `3498971cd364028a061cedd4d48eec1b91fc65190e702812c4ebac9693b889d6` |
| 匹配的动作/状态统计 | `runs/full_4gpu_seed7_20261202T015921Z/dataset_stats.json` | 1,693 B；SHA-256 `0369d5aaf44f0c050a4610a10a8db0d13801c9dd8f3880f50d3570a8e1161a4d`；[Git 副本](../results/vjepa_policy_eval_20261206/runs/full_4gpu_seed7_20261202T015921Z/dataset_stats.json) |
| 冻结 V-JEPA 2.1 编码器 | `weights/vjepa2_1_vitl_dist_vitG_384.pt` | 5,151,198,524 B；SHA-256 `7ea9b7cb4a75d10644a8a8d42cff9e177b10dca8f02173f0eaf2b0bed82838c6` |
| T5 指令嵌入缓存 | `cache/libero_t5/` | 40 个 `*.t5_len128.pt`，约 81 MB；原实例另备 `vjepa_policy_t5_cache.tar`，SHA-256 `382c5903b9477b77e076d497893a4f1b1dfebd4fb2fa1d1ff91bfe23cbbb52ad` |

原实例的 `manifests/vjepa_policy_delivery.sha256` 记录以上四项以及 40 个缓存文件的逐文件 SHA-256；[Git 副本](../results/vjepa_policy_eval_20261206/manifests/vjepa_policy_delivery.sha256) 可用于接收端核对。统计文件同样存在于 `cache/libero_quantile_stats.json`，其哈希与运行目录中的版本相同。**只做推理或闭环评测，不需要** `rlds.tar`、四套训练 LeRobot 数据、44.5GB 原始 T5-XXL 权重或优化器状态。若要继续训练、重训 CAPE/ID 或复现数据预处理，则需另备训练数据与转换脚本。

## 接收端核验

将资产按表中相对路径放在接收端的 `BASE` 下，T5 压缩包解到同一目录（得到 `cache/libero_t5/`）：

```bash
BASE=/path/to/vjepa_policy
tar -xf "$BASE/vjepa_policy_t5_cache.tar" -C "$BASE"
cd "$BASE"
sha256sum -c manifests/vjepa_policy_delivery.sha256
```

应显示所有文件 `OK`。如果直接挂载原共享盘，跳过解包，直接从 `cd "$BASE"` 开始核验。`sha256sum` 会读取约 7.5GB 数据，需等待一段时间。不要仅凭文件名判断是同一权重。

## 评测代码和环境

- 使用 `breez3young/VJEPA-Policy` 的固定提交 `d0e75c44463f85942f3580813fbcfe904cc0cf15`；LIBERO 仿真源码固定提交 `8f1084e3132a39270c3a13ebe37270a43ece2a01`。
- 本次训练数据的夹爪标签是 **−1=张开、+1=闭合**。官方该提交的服务端按 0/1 标签执行 `1−2g`，会使本权重的夹爪动作反向。评测时必须应用本仓库 [接口修正脚本](../tools/vjepa_policy_repro/fix_libero_eval_protocol.py)，或使用等效的[远端原始 diff](../results/vjepa_policy_eval_20261206/patches/libero_eval_protocol.diff)。补丁还对齐了客户端的相机/任务键、NumPy 图像输入，以及这台容器的 EGL 设备映射。改变评测接口需在结果中报告；不要把补丁当作官方原版。
- 策略服务和 LIBERO 仿真分别使用独立 Python 环境。实际运行环境的包版本清单见 [policy](../results/vjepa_policy_eval_20261206/manifests/policy_eval_pip_list.txt) 和 [LIBERO](../results/vjepa_policy_eval_20261206/manifests/libero_eval_pip_list.txt)。策略端验证过的关键组合是 NumPy 1.26.4、PyArrow 17.0.0、openpi-client 0.1.2；仿真端为 robosuite 1.4.1、MuJoCo 3.2.3、Gym 0.25.2。这个清单记录了实际环境，不能替代在新机器上的导入及 10-episode 冒烟。

在固定提交的 VJEPA Policy 仓库执行接口修正：

```bash
python /path/to/CAPE-vs-ID/tools/vjepa_policy_repro/fix_libero_eval_protocol.py /path/to/VJEPA-Policy
```

然后按 [官方 LIBERO 评测指南](https://github.com/breez3young/VJEPA-Policy/blob/release/examples/libero/README.md)准备两个解释器、LIBERO 的 BDDL/资产/初始状态和 `LIBERO_CONFIG_PATH`；给官方评测启动器传 `RUN_DIR`、`CHECKPOINT`、`DATASET_STATS`、`VJEPA2_ENCODER_CHECKPOINT`、`TEXT_EMBEDDING_CACHE`、`POLICY_PYTHON`、`LIBERO_PYTHON`。本次原实例所用的[启动脚本快照](../results/vjepa_policy_eval_20261206/run_libero_eval_v2.sh)包含这些变量；在别的机器上先修改其中写死的 `BASE` 路径。先做 10 episode 冒烟，再运行 40×50 完整评测。

本次容器虽有四张计算 GPU，MuJoCo EGL 只枚举设备 0；补丁让四个客户端都使用 EGL 0，四个策略服务分别使用 GPU 0–3。协作者机器若 EGL 设备映射不同，应先实测，记录任何修改。报告本模型的结果时，明确所用检查点 SHA、统计文件 SHA、评测补丁 SHA、任务覆盖数和成功率。
