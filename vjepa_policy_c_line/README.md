# C 线代码：ID / CAPE 辅助目标接入 V-JEPA Policy（2026-12-09）

设计预注册：`docs/C线_VJEPA接入设计.md`；过程与冒烟结果：`docs/IDvsCAPE_实验记录.md` §29。
工作副本在 `E:\world_model\vjepa_policy\c_line\`（本目录为其快照，改动请在工作副本改后重新同步）。

## 文件

- `aux_heads.py` — IDHead（反演头：相邻时间片隐变量→4 步动作块，L2）与 CAPEHead
  （动作查询交叉注意解码 + g_φ 投影；三分支 {u1,u2,u_T} 逐对 InfoNCE，τ=0.07，
  负例=批内他行+时间邻 T3+换动作分支）。几何常量以运行时掩码为准：
  224px、每片 392 token、n_ctx=392、n_tgt=1568、10 帧。
- `aux_policy.py` — `AuxVJEPAPolicy(VJEPAPolicy)`：官方 forward 逐行复刻 + 第三损失项
  `+ λ·L_aux`（梯度经 prediction 进预测器共享主干）；`AUX_INIT_CKPT` 全量续载
  checkpoint（键审计：missing 仅限 aux_head.*）。
- `c_train_entry.py` — 4090 三臂入口：类替换注入（`vp.VJEPAPolicy = AuxVJEPAPolicy`
  后调用官方 `train_vjepa_policy.main()` 原文，保住 packed-state 契约的同一性检查）。
  环境变量 `AUX_ARM={none,id,cape}`、`AUX_LAM`、`AUX_INIT_CKPT` 选臂。
- `smoke_aux_heads.py` / `gpu_smoke_c_line.py` — CPU/GPU 冒烟（均已通过；GPU 版需
  checkpoint + T5 缓存路径，见脚本头）。

## 4090 启动（在官方 release @ d0e75c4 根目录，环境按 docs/VJEPA_POLICY_REMOTE_RUN.md）

1. 50 步标定段：跑 `AUX_ARM=id` 与 `AUX_ARM=cape` 各 50 步（不训练），取 L_ID、L_gc
   均值 → `λ_CAPE = 0.05 × mean_L_ID/mean_L_gc`，数值记入实验日志。
2. 三臂（同 flags 同 seed）：
   `AUX_ARM=<arm> AUX_LAM=<λ> AUX_INIT_CKPT=<step021360.pt> python c_train_entry.py <复现命令原 flags>`
3. 输出 checkpoint 的 "predictor" state 含 `aux_head.*` 键——**评测 serving 前须剥离**
   （剥离脚本待写，逻辑=删 `aux_head.` 前缀键后另存）。

官方 release 零改动；一切偏离记录于实验日志。
