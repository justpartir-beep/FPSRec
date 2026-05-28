# FPSRec 论文解读与代码映射

本文档对应本地实现 `SIGIR25/baseline/FPSRec-main`，目标论文是：

- `FPSRec: Unleash LLMs Potential in Social Recommendation for Mitigating Fine-grained Popularity Bias`

匿名仓库当前返回 `403`，因此本文档以本地 PDF 和当前代码实现为准。

## 1. 论文核心思想

这篇工作要解决的问题不是普通的 social recommendation，而是“细粒度流行度偏差”下的社会化推荐。作者的直觉是：

1. 传统 social recommendation 只把社交边当作辅助信号，但没有显式刻画“高活跃用户/低活跃用户”和“高流行 item/低流行 item”之间的边界结构。
2. 这种边界结构会导致低活跃用户更难得到有效表示，也更容易被头部 item 吸走，形成 popularity bias。
3. 作者提出 `TIME` 去识别高低活跃边界用户和高低流行边界 item，再让 `LLM` 利用高活跃用户的行为模式为低活跃用户补充伪交互。
4. 最终模型不是单视图，而是同时维护四个潜空间：
   - `user-social`
   - `user-item`
   - `augmented user-item`
   - `item-user`
5. 在训练上，FPSRec 不是只做一个 BPR，而是同时优化：
   - user-item BPR
   - social-graph BPR
   - social graph implicit constraint
   - cross-view alignment

本地实现保持了这个数据流，但把论文里没有完全可见的细节固化成可复现实验假设，尤其是：

- `LLM` 默认替换为离线可重复的 `offline_pattern` backend。
- GNN 聚合改成纯 PyTorch 的 attention-weighted mean aggregation，不依赖 `torch-geometric`。
- `TIME` 用训练图上的跨组重叠结构系数近似边界打分。

## 2. 数据与预处理

### 2.1 本地数据入口

- `Ciao`
  - `SIGIR25/dataset/review/Ciao/dataset/rating.txt`
  - `SIGIR25/dataset/review/Ciao/dataset/trustnetwork.txt`
- `Epinions`
  - `SIGIR25/dataset/review/Epinions/dataset/reviews.rar`
  - `SIGIR25/dataset/review/Epinions/dataset/userTrust.csv`
  - `SIGIR25/dataset/review/Epinions/dataset/userTrusted.csv`
- `Yelp`
  - `SIGIR25/baseline/HDSR-main/data/Yelp2018/train.txt`
  - `SIGIR25/baseline/HDSR-main/data/Yelp2018/valid.txt`
  - `SIGIR25/baseline/HDSR-main/data/Yelp2018/test.txt`
  - `SIGIR25/baseline/HDSR-main/data/Yelp2018/SG.txt`

### 2.2 预处理代码位置

- 主入口：`src/preprocess_fpsrec.py`
- 核心逻辑：`src/fpsrec/preprocessing.py`

### 2.3 预处理流程

当前实现的统一流程是：

1. 解析原始交互和社交边。
2. 去重同一 `(user, item)` 的重复交互，保留最后一条。
3. 按数据集策略过滤交互和社交图。
4. 基于随机种子做 `80/10/10` 切分。
5. 把 user/item remap 到连续整数 id。
6. 保存为：
   - `train.tsv`
   - `valid.tsv`
   - `test.tsv`
   - `social.tsv`
   - `metadata.json`

### 2.4 数据集策略

代码位置：`src/fpsrec/preprocessing.py` 中的 `DATASET_POLICIES`

本地实现没有机械执行“用户和物品都 iterative 5-core”，原因是论文 Table 1 的统计和严格 item 5-core 明显矛盾。当前策略是：

| Dataset | 代码策略 | 原因 |
| --- | --- | --- |
| `Ciao` | `interaction_subgraph`，不做 user 5-core | 论文 Table 1 的 item 数和 interaction 数接近原始长尾规模，严格 5-core 会把 item 数压到 1 万级，和论文不一致 |
| `Epinions` | `user 5-core + interaction_subgraph` | 该数据原始用户规模太大，需要收紧到论文量级；当前代码先用更保守的用户侧 5-core |
| `Yelp` | `full_social`，保留完整 interaction 和 social 图 | 本地 `Yelp2018` 的 interaction/item/social 规模已经非常接近论文 |

### 2.5 当前本地统计

当前已经落盘的 `seed_2024` 统计如下：

| Dataset | Users | Items | Interactions | Social Links | 备注 |
| --- | --- | --- | --- | --- | --- |
| `Ciao` | `10983` | `112807` | `302666` | `130460` | 和论文量级接近，social link 几乎对齐 |
| `Yelp` | `30358` | `22123` | `441304` | `981458` | interaction/item 已对齐，social 图仍略低于论文表 1 |
| `Epinions` | 运行中/待刷新 | 运行中/待刷新 | 运行中/待刷新 | 运行中/待刷新 | 代码已支持，正式统计取决于完整扫描结果 |

这些统计都保存在 `data/processed/<dataset>/seed_<seed>/metadata.json`。

## 3. 方法模块解读

### 3.1 Preliminaries

论文把输入拆成两个图：

- user-item interaction graph `G_V`
- user-user social graph `G_U`

本地实现中的对应对象：

- recommendation domain：
  - `FPSRecDataBundle.train`
  - `FPSRecDataBundle.valid`
  - `FPSRecDataBundle.test`
- social domain：
  - `FPSRecDataBundle.social`

### 3.2 Embedding Layer

论文里的 embedding layer 包含：

- user embedding
- item embedding
- relation/rating embedding

代码对应：

- 文件：`src/fpsrec/model.py`
- 类：`FPSRecModel`
- 参数：
  - `self.user_embedding`
  - `self.item_embedding`
  - `self.rating_embedding`

这里我使用共享 user/item/rating embedding，然后让不同视图通过不同图结构和损失发生分化，而不是复制多套 embedding。

### 3.3 Social Graph Implicit Aggregation

论文这里做两件事：

1. 用 social random walk 得到 co-occurrence。
2. 用 `L_SIM` 约束社会图隐式拓扑相似性。

代码对应：

- social co-occurrence 预计算：
  - 文件：`src/fpsrec/data.py`
  - 函数：`FPSRecDataBundle._build_social_cooccurrence`
- `L_SIM`：
  - 文件：`src/fpsrec/model.py`
  - 函数：`FPSRecModel._sim_loss`
  - 汇总位置：`FPSRecModel.compute_losses`

实现说明：

- 随机游走参数使用计划中的默认值：
  - `random_walks=10`
  - `walk_length=20`
  - `window_size=5`
- 本地实现把 co-occurrence 归一化成 `sim_w`，再做加权 pairwise logistic loss。

### 3.4 TIME

论文的 TIME 目标是找：

- 高活跃/低活跃边界用户
- 高流行/低流行边界 item

代码对应：

- 文件：`src/fpsrec/data.py`
- 函数：`FPSRecDataBundle._get_time_artifacts`

实现拆解：

1. 先统计 train split 中的 user activity 和 item popularity。
2. 以中位数把 user 分成 `low/high activity`，item 分成 `low/high popularity`。
3. 计算跨组 overlap：
   - 用户侧：共享 item 的低活跃用户和高活跃用户
   - item 侧：共享 user 的低流行 item 和高流行 item
4. 用论文式结构系数近似：
   - `overlap / sqrt(deg_a * deg_b)`
5. 取 top `boundary_ratio=0.2` 作为 boundary users / boundary items。

这里的“overlap subgraph”原文图示并不完整可见，所以本地实现使用训练图上的跨组重叠结构系数作为可复现替代。

### 3.5 LLM Interaction Pattern Exploitation

论文里是：

- 用 prompt 把高活跃用户的行为模式给 LLM
- 让 LLM 为低活跃用户生成潜在交互
- 结果写回 augmented interaction graph

本地实现对应：

- 文件：`src/fpsrec/data.py`
- 函数：`FPSRecDataBundle._build_augmented_edges`
- 后端：`offline_pattern`

离线 backend 的逻辑是：

1. 对每个 low-activity boundary user，找 TIME 中最相似的 high-activity boundary users。
2. 收集这些高活跃用户看过、而当前低活跃用户没看过的 item。
3. 用下式打伪边分数：
   - `user similarity`
   - `inverse item popularity`
   - `boundary bonus`
   - `source rating`
4. 取 top-k 生成伪交互，并写入 augmented interaction graph。

这一步不调用外部 API，因此可重复、可离线运行。

### 3.6 Cross-View Alignment

论文里有三项：

- social similarity loss
- interaction similarity loss
- KD loss

代码对应：

- 文件：`src/fpsrec/model.py`
- 函数：
  - `FPSRecModel._similarity_alignment`
  - `FPSRecModel._kd_loss`
  - `FPSRecModel.compute_losses`

四个潜空间在代码里直接对应 `ViewOutputs`：

- `user_social`
- `user_item`
- `user_aug`
- `item_user`

本地对齐方式：

- `social similarity`：让 social view 和 interaction view 在社交边上的余弦相似度接近。
- `interaction similarity`：让 original interaction view 和 augmented interaction view 在 TIME 边界 pair 上接近。
- `KD`：让 `user_aug + item_user` 的 teacher logits 去蒸馏 `user_social + projected item embedding` 的 student logits。

### 3.7 User-item BPR

论文这部分的三个关键词是：

- explicit rating attention
- structural coefficient attention
- LLM attention

代码对应：

- attention 权重构造：
  - 文件：`src/fpsrec/model.py`
  - 函数：`FPSRecModel._interaction_edge_weights`
- user-item 传播：
  - 函数：`FPSRecModel._encode_interaction_view`
- BPR：
  - 函数：`FPSRecModel._chunked_bpr`

本地实现里三类 attention 被编码成边特征：

- `rating / 5`
- `struct_weight`
- `llm_weight`

然后用可学习参数 `self.attention_logits` 做线性组合，得到每条边的 message weight。

### 3.8 Social-graph BPR

论文这里更简单，只做 social graph 上的 user-user 表示和 BPR。

代码对应：

- social encoder：
  - `FPSRecModel._encode_social_view`
- social BPR：
  - `FPSRecModel._chunked_social_bpr`

### 3.9 Final Objective

论文最后的总目标：

- `L = L_BPR^R + λ1 L_BPR^S + λ2 L_SIM + λ3 L_CVA`

代码对应：

- 文件：`src/fpsrec/model.py`
- 函数：`FPSRecModel.compute_losses`

这里同时汇总：

- `bpr_ui`
- `bpr_social`
- `sim`
- `cva`
- `reg`

## 4. 公式到代码映射

| 论文公式 | 论文含义 | 代码位置 | 本地实现说明 |
| --- | --- | --- | --- |
| `(1)` `s_{u1u2}` | social pair 初始匹配分数 | `src/fpsrec/model.py` / `FPSRecModel._sim_loss` | 用 social view 表示做点积，底层 embedding 来自共享 `user_embedding` |
| `(2)` `L_SIM` | social graph implicit constraint | `src/fpsrec/model.py` / `FPSRecModel._sim_loss` | 用加权 pairwise logistic loss 近似 NLGL |
| `(3)` `w_{t1t2}` | TIME 结构系数 | `src/fpsrec/data.py` / `FPSRecDataBundle._get_time_artifacts` | 用跨组 overlap / `sqrt(deg_a deg_b)` 近似 |
| `ŵ_{t1t2}` | TIME 归一化结构系数 | `src/fpsrec/data.py` / `FPSRecDataBundle._get_time_artifacts` | 在 user/item 维度上做 max-normalization |
| `(4)` `L_SSL^S` | social similarity loss | `src/fpsrec/model.py` / `FPSRecModel._similarity_alignment` | 用 social 边上的 pairwise cosine MSE 实现 |
| `(5)` `L_SSL^{AI}` | interaction similarity loss | `src/fpsrec/model.py` / `FPSRecModel._similarity_alignment` | 用 TIME 边界 pair 上的 original/augmented interaction cosine MSE 实现 |
| `(6)` `L_KD` | social-view student / interaction-view teacher | `src/fpsrec/model.py` / `FPSRecModel._kd_loss` | 用 teacher/student 两类二元 logits 的 KL 实现 |
| `(7)` `L_CVA` | cross-view alignment 总损失 | `src/fpsrec/model.py` / `FPSRecModel.compute_losses` | 三项加权求和 |
| `(8)` `h_{R,u}^{(l)}` | 多注意力 user-item 聚合 | `src/fpsrec/model.py` / `FPSRecModel._encode_interaction_view` | 对 item 消息做 weighted mean aggregation |
| `(9)` GNN aggregation | neighbor sampling + GNN | `src/fpsrec/data.py` / `_sample_by_source` + `src/fpsrec/model.py` / `_encode_interaction_view` | 先按 user 采样，再做纯 PyTorch 聚合 |
| `(10)` `\hat h_{R,u}` | user pooling | `src/fpsrec/model.py` / `_encode_interaction_view` | 所有层表示做 mean pooling |
| `(11)` `\hat h_{R,i}` | item pooling | `src/fpsrec/model.py` / `_encode_interaction_view` | 所有层表示做 mean pooling |
| `(12)` `s(u,i)` | user-item 相似度 | `src/fpsrec/model.py` / `_chunked_bpr` | 用 final user/item 表示点积 |
| `(13)` `L_BPR^R` | user-item BPR | `src/fpsrec/model.py` / `_chunked_bpr` | 标准 `-log sigmoid(pos-neg)` |
| `(14)` `h_{S,u}^{(l)}` | social graph GNN 聚合 | `src/fpsrec/model.py` / `_encode_social_view` | 对 social neighbor 做 weighted mean aggregation |
| `(15)` `\hat h_{S,u}` | social user pooling | `src/fpsrec/model.py` / `_encode_social_view` | 跨层 mean pooling |
| `(16)` `s(u,v)` | social pair 相似度 | `src/fpsrec/model.py` / `_chunked_social_bpr` | 用两个 user final 表示点积 |
| `(17)` `L_BPR^S` | social graph BPR | `src/fpsrec/model.py` / `_chunked_social_bpr` | 标准 `-log sigmoid(pos-neg)` |
| `(18)` 总目标 | 全部模块联合训练 | `src/fpsrec/model.py` / `FPSRecModel.compute_losses` | `bpr_ui + λ1*bpr_social + λ2*sim + λ3*cva + reg` |

## 5. 训练与评估流水线

### 5.1 训练入口

- FPSRec：`src/run_fpsrec.py`
- HDSR-like 对照：
  - `src/run_hdsr_time.py`
  - 其内部调用 `experiment="hdsr_plain"` 和 `experiment="hdsr_time"`

### 5.2 Trainer

核心训练器在：

- `src/fpsrec/trainer.py`

关键函数：

- `run_single_experiment`
- `run_grid_search`

训练流程是：

1. 读取配置 `config/fpsrec_default.yaml`
2. 构造 `FPSRecDataBundle`
3. 构造 TIME / SGIA / augmented interactions 等派生特征
4. 采样 negative items / negative users
5. 全图前向计算四个 view
6. 计算四类 loss
7. 在 valid 上 early stop
8. 在 test 上导出最终指标
9. 保存：
   - `best_model.pt`
   - `metrics.json`

### 5.3 评估器

文件：`src/fpsrec/eval.py`

评估使用：

- `R@20/50/100`
- `N@20/50/100`
- `P@20/50/100`
- `HR@20/50/100`

实现方式是分 user batch 和全 item 矩阵乘，避免为 Epinions 构造完整 `user x item` 超大矩阵。

## 6. 环境与运行命令

### 6.1 环境

文件：`environment.yml`

推荐命令：

```bash
cd /root/shared-nvme/yby/socialrec_FPSRec/SIGIR25/baseline/FPSRec-main
conda env create -f environment.yml
conda activate fpsrec-sigir25
```

### 6.2 预处理

```bash
cd src
python preprocess_fpsrec.py --dataset all --seeds 2024 2025 2026 2027 2028
```

### 6.3 FPSRec 单次训练

```bash
cd src
python run_fpsrec.py --dataset Ciao --seed 2024 --config config/fpsrec_default.yaml --llm-backend offline_pattern
```

### 6.4 网格搜索

```bash
cd src
python run_fpsrec.py --dataset Yelp --seed 2024 --config config/fpsrec_default.yaml --search
```

### 6.5 HDSR+TIME 风格对照

```bash
cd src
python run_hdsr_time.py --dataset Epinions --seed 2024 --config config/fpsrec_default.yaml
python run_hdsr_time.py --dataset Yelp --seed 2024 --config config/fpsrec_default.yaml
```

### 6.6 结果汇总

```bash
cd src
python summarize_results.py --results-root ../results
```

## 7. 当前本地代码解读

### 7.1 关键文件

| 文件 | 作用 |
| --- | --- |
| `src/preprocess_fpsrec.py` | 数据重建入口 |
| `src/fpsrec/preprocessing.py` | 原始数据解析、过滤、切分、remap |
| `src/fpsrec/data.py` | 训练期数据封装，TIME、SGIA、offline LLM 伪边生成 |
| `src/fpsrec/model.py` | 四视图编码器、BPR、SIM、CVA 总损失 |
| `src/fpsrec/eval.py` | Top-K 评估 |
| `src/fpsrec/trainer.py` | 训练、early stop、grid search、结果落盘 |
| `src/run_fpsrec.py` | FPSRec CLI |
| `src/run_hdsr_time.py` | 本地 HDSR-like / HDSR+TIME 对照入口 |
| `src/summarize_results.py` | 多次运行聚合汇总 |

### 7.2 四个潜空间在代码中的落点

| 潜空间 | 代码变量 |
| --- | --- |
| `user-social` | `ViewOutputs.user_social` |
| `user-item` | `ViewOutputs.user_item` |
| `augmented user-item` | `ViewOutputs.user_aug` |
| `item-user` | `ViewOutputs.item_user` |

## 8. 当前本地实验产物

当前已经生成的结果文件：

- `results/fpsrec/Ciao/seed_2024/metrics.json`
- `results/fpsrec/Yelp/seed_2024/metrics.json`
- `results/summary_metrics.csv`
- `results/summary_metrics.md`

这些结果目前是 smoke run 级别：

- `Ciao`: `max_epochs=1`
- `Yelp`: `max_epochs=1`

它们证明：

1. 预处理输出可以直接喂给模型。
2. SGIA 随机游走、TIME、offline LLM augment、CVA、双 BPR 和评估链路可以完整跑通。
3. 结果文件和汇总脚本已经正常落盘。

如果要复现论文主表，需要继续执行：

1. 先完成每个数据集的 validation search。
2. 固定最佳配置。
3. 再做 `2024~2028` 五个 seed 的最终 test。

## 9. 复现假设与偏差

这部分非常关键，因为匿名仓库不可见，很多细节只能通过论文和工程判断来补。

### 9.1 已显式固化的假设

1. `LLM` 默认使用 `offline_pattern`，不调用外部模型。
2. 聚合器采用纯 PyTorch 的 weighted mean message passing。
3. `TIME` 的边界打分使用训练图上的跨组重叠结构系数近似。
4. `Pooling` 使用 mean pooling。
5. neighbor sampling 用按源节点抽样的固定比例实现。

### 9.2 和论文/匿名代码可能存在的差异

1. 论文写了 `5-core`，但 Table 1 的若干统计与严格 item 5-core 明显冲突。
2. `TIME` 原文图和部分推导不完整，本地实现只能保留其“跨组边界识别”思想，而不是逐像素还原。
3. 原文 `LLM` 通过 prompt 直接生成 item/rating，本地为了可复现改成结构相似用户驱动的离线 pseudo-edge 生成。
4. 论文声称把 `TIME` 接到 `HDSR` 和 `GBSR` 上做 universality 分析；当前代码先实现了本地 `HDSR-like` 和 `HDSR+TIME` proxy，而不是直接重写原始 `torch-geometric` HDSR。

### 9.3 建议的后续验证点

1. `Epinions` 正式 rebuilt 统计是否能进一步贴近 `30,671 / 195,903 / 680,287 / 281,779`。
2. `Yelp` social graph 是否需要完全回退到原始 `SG.txt` 的全量保留口径。
3. `neighbor_sampling_percent=0.4` 是否能在本地 search 中复现论文敏感性趋势。
4. `embedding_dim=64` 是否仍然是本地最优。
