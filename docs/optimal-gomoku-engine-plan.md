# 五子棋自动程序最优增强方案

## 结论

最优路线不是立刻换引擎，而是建立一套可持续成长的“谱库优先、反谱纠错、引擎兜底”系统。

当前我们连败的主要原因不是 Rapfi 算力不够，而是对手有更深的开局树。尤其我们执白，在无禁手规则下理论处于劣势，如果每盘都让本地引擎从开局现场裸算，很容易走进对方已经准备好的必胜分支。

最终目标：

1. 命中谱库时秒下。
2. 输棋后自动生成反谱。
3. 所有新增走法必须经过对手配置验毒。
4. 脱谱后再交给 Rapfi 长时搜索。
5. 后续可接 KataGomo/其他引擎做交叉验证，但不作为第一优先级。

## 最终架构

```text
图像识别/棋盘状态
        |
        v
走法历史重建
        |
        v
谱库拦截层
  - 主开局库 Opening Book
  - 反谱库 Counter Book
  - 黑名单 Anti-Book
  - 八方向对称归一
        |
        | 命中
        v
直接输出落点

        | 脱谱
        v
候选生成层
  - Rapfi MultiPV 候选
  - RenjuNet 离线棋谱候选
  - 历史败局反谱候选
  - 低流行度偏门候选
        |
        v
验毒层
  - 用对手时间配置模拟黑方搜索
  - 拒绝 +M 必胜分支
  - 拒绝两步后自杀分支
  - 保留最长求生或评估回暖走法
        |
        v
引擎兜底层
  - Rapfi 深算
  - 后续可选 KataGomo 对照
```

## 第一优先级：谱库系统升级

### 1. 从手写字典升级为 Trie

当前 `OPENING_BOOK_REPLIES` 是精确 tuple 字典，适合少量补丁，但不适合大量棋谱。

建议改成 Trie：

- 每个节点表示一个局面前缀。
- 子节点表示下一手。
- 节点保存权重、来源、胜负标签、验毒状态。
- 支持多分支选择，而不是只有一个固定回复。

节点字段建议：

```text
move
children
weight
source
visit_count
win_count
loss_count
poison_score
verified
best_reply
```

### 2. 八方向对称归一

必须做。否则同一个陷阱旋转或镜像后，会被当成全新局面，导致反谱库膨胀。

对每个历史局面生成 8 种形态：

- 原图
- 旋转 90 度
- 旋转 180 度
- 旋转 270 度
- 水平镜像
- 垂直镜像
- 主对角线镜像
- 副对角线镜像

取字典序最小的走法序列作为 canonical key。

查询流程：

1. 当前棋局 canonicalize。
2. 在 Trie 里查 canonical key。
3. 找到推荐点。
4. 用 inverse transform 转回真实棋盘坐标。

收益：

- 一条反谱覆盖 8 个等价局面。
- 大幅减少重复补丁。
- 增强早盘变体命中率。

## 第二优先级：自动反谱系统

每次输棋后自动做三件事：

### 1. 记录败局

保存完整落子序列，例如：

```text
h8g9f9g8g7f7e6f6...
```

同时保存：

- 我方颜色
- 对手配置
- 输棋手数
- 是否 30 手内速败
- 当时程序推荐来源

### 2. 回溯关键白棋点

我们执白时，重点扫描：

- 第 4 手
- 第 6 手
- 第 8 手
- 第 10 手
- 第 12 手

对每个白棋决策点生成候选：

- 原实战走法
- Rapfi 推荐走法
- Rapfi candidates
- RenjuNet 常见走法
- 附近战术候选
- 已有反谱候选

### 3. 对候选验毒

验毒方式：

1. 模拟白棋下候选点。
2. 切换黑方。
3. 用对手同等配置搜索，例如：

```text
rule = 0
threads = 8
turnTime = 7000
matchTime = 180000
candRange = 3
```

判定规则：

- 黑方评估 `+M`：该白棋候选有毒。
- 黑方非 `+M`：暂时可用。
- 全部候选都有毒：选择 `+M` 距离最长的求生手。
- 如果某候选两步后导致白方 `-M`：降权或拉黑。

最终输出：

- safe reply 写入 Counter Book。
- poisoned move 写入 Anti-Book。
- 不确定走法进入待长算队列。

## 第三优先级：执白偏门脱谱库

执白不能只走最常见定式，因为对手开局库里很可能已经有完整应对。

但偏门不是乱下。偏门候选必须满足：

1. 不被黑方立即算出 `+M`。
2. 和 Top 1 的评估差距在可接受范围内。
3. 在 RenjuNet 或已知库里的出现率较低。
4. 后续分支复杂度高。
5. 不允许远离主战场的无意义脱先。

推荐策略：

```text
如果 Top 1 = -150
Top 2 = -165
Top 3 = -190

且 Top 3 不被验毒、出现率低、分支复杂，
则优先写入白棋偏门库。
```

目标不是理论最优，而是把对手拖出熟谱。

## 第四优先级：离线棋谱库导入

RenjuNet 棋谱库适合作为候选源，不适合作为直接答案。

正确用法：

1. 下载 RenjuNet 离线库。
2. 解析 `<game><move>`。
3. 按当前 prefix 统计下一手频率。
4. 把高频走法加入候选列表。
5. 统一交给 Rapfi 验毒。

禁止做法：

- 不要因为某手在人类棋谱里常见就直接落子。
- 不要跳过对手配置验毒。
- 不要把 RenjuNet 当成必胜谱。

当前项目已经开始实现这一层：

```text
wuziqi_detector/renjunet.py
wuziqi_detector/counterbook.py
```

## 第五优先级：引擎升级策略

短期不建议优先换引擎。

理由：

- Rapfi 在 CPU 和有限时间环境下非常强。
- 当前主要短板是开局库，不是中盘算力。
- 换引擎成本高，包括协议适配、坐标转换、时间管理、输出解析。

推荐路线：

1. 继续以 Rapfi 为主引擎。
2. 把 Rapfi 用于候选生成和验毒。
3. 后续接 KataGomo 或其他 NN 引擎作为第二意见。
4. 只有当谱库系统成熟后，再考虑引擎替换。

## 数据文件建议

建议新增：

```text
data/books/main_book.jsonl
data/books/counter_book.jsonl
data/books/anti_book.jsonl
data/books/renjunet-games.xml.gz
data/losses/loss_games.jsonl
data/reports/counterbook_reports/
```

### main_book.jsonl

保存主开局库。

```json
{"sequence":"h8g9f9g8","next":"g7","color":"black","weight":100,"source":"manual","verified":true}
```

### counter_book.jsonl

保存反谱结果。

```json
{"prefix":"h8g9f9g8g7f7e6","reply":"f5","color":"white","source":"loss_review","verified":true,"black_eval":"42"}
```

### anti_book.jsonl

保存有毒走法。

```json
{"prefix":"h8g9f9g8g7f7e6","bad_move":"f6","reason":"black_forced_mate","black_eval":"+M13"}
```

## 推荐执行路线

### 当前完成状态总览

截至当前代码状态：

- 阶段 1 反谱器基础版已完成：已有败局记录、关键白棋点扫描、候选生成、自对弈确认、triage 报告和 Anti-Book 沉淀流程。
- 阶段 2 Trie 谱库已完成：`OpeningBook` 使用 Trie 节点，支持 JSONL 主谱、反谱、偏门谱导入。
- 阶段 3 八方向对称归一已完成：谱库命中和 Anti-Book 深前缀封锁已接入对称等价局面。
- 阶段 4 Anti-Book 文件化整合已完成：GUI 与本地桥接的开局谱、引擎 fallback、最终推荐都会经过 Anti-Book 拦截。
- 阶段 5 执白偏门库已完成候选生成、晋级管线、首轮覆盖率验收，以及 Avoid 自动沉淀：`white_surprise_book.py` 已生成批量偏门候选，`promote_offbeat_book.py` 已能把符合条件的 safe 候选晋级到 `data/books/white_offbeat_book.jsonl`，并被 GUI 与本地桥接默认加载；`triage_selfplay.py` 会把确认失败的分支自动写入 rejected 和 Anti-Book。

阶段 5 的首轮覆盖率验收已达成：文档目标是“常见黑棋前三手至少 3 条白棋可选偏门线”，当前 `white_offbeat_book.jsonl` 已保留 3 条 verified 偏门线。已确认失败的偏门线沉淀到 `data/books/white_offbeat_book_rejected.jsonl` 和 `data/books/anti_book.jsonl`，后续不要重复实现偏门生成器，而是继续做实战命中统计、质量审计和覆盖扩展。

### 阶段 1：巩固当前反谱器

状态：已完成基础版，后续只需随新败局持续追加数据。

目标：

- 每输一盘都能自动扫描关键白棋点。
- 自动生成可写入开局表的候选。
- 所有候选都经过黑方验毒。

验收标准：

- 输入一条 Gomocalc 败局 URL。
- 输出第 4/6/8/10/12 手的候选报告。
- 明确标记 safe、poison、longest survival。

### 阶段 2：实现 Trie 谱库

状态：已完成。

目标：

- 替换手写 `OPENING_BOOK_REPLIES`。
- 支持多来源、多权重、多分支。
- 支持 JSONL 导入导出。

验收标准：

- 当前已有手写开局表全部迁移进 Trie。
- 单测确认旧分支全部命中。
- 脱谱时正常回退到引擎。

### 阶段 3：实现对称归一

状态：已完成。

目标：

- 同形局面旋转/镜像后仍能命中同一条谱。

验收标准：

- 一条反谱插入后，8 种对称局面都能查到。
- 返回坐标能正确逆变换回真实棋盘。

### 阶段 4：实现 Anti-Book

状态：已完成。

目标：

- 输过的毒手不再重复走。
- 即使引擎短算推荐，也会被 Anti-Book 拦截。

验收标准：

- 最新败局里的旧毒手 `F6` 被封禁。
- 同前缀下优先返回已验证的 `F5`。

### 阶段 5：生成执白偏门库

状态：已完成候选生成、晋级管线初版、首轮覆盖率验收和 Avoid 自动沉淀；后续转入实战闭环、质量审计与持续扩展。

目标：

- 针对 Gomocalc 常见开局，生成低流行度但安全的白棋分支。

验收标准：

- 对常见黑棋前三手，至少生成 3 条白棋可选偏门线。
- 每条线经过黑方 7 秒验毒。
- 不出现即时 `+M`。

当前 verified 偏门线：

- `h8i9g7g9f10 -> i10`，batch23 三轮确认保留，`black_eval=-M64` 表示黑方被迫输。
- `h8i9h6i10h7 -> h9`，batch3 多轮确认保留，当前也在反谱库中以更高权重优先命中。
- `h8i9g7g9f6 -> i10`，batch6 多轮确认保留，当前也在反谱库中以更高权重优先命中。

已确认失败并排除的偏门线记录在 `data/books/white_offbeat_book_rejected.jsonl`，包括 batch1、batch4 旧线以及本轮 white-offbeat expand 确认失败的 3 条 target_long_star 分支。后续 `triage_selfplay.py` 默认会把新的 `Avoid For Now` 行自动写入 rejected 和 Anti-Book。

## 胜率提升指标

建议用这些指标判断是否真的变强：

1. 同一败局不再重复输。
2. 30 手内速败数量下降。
3. 开局表命中率上升。
4. Anti-Book 命中次数上升。
5. 脱谱后平均坚持手数增加。
6. 对 Gomocalc 的胜/和/负记录逐步改善。

## 最重要的原则

1. 谱库优先，裸算兜底。
2. 输棋必须沉淀为数据。
3. 所有候选必须验毒。
4. 执白要偏门，但不能自杀。
5. 先做对称归一，再大规模扩库。
6. 不要迷信单一引擎。
7. 不要把网上棋谱直接当答案。

## 推荐下一步

当前已完成：

```text
反谱器基础版
Trie 谱库 + 八方向对称归一 + Anti-Book 文件化整合
执白偏门候选生成
偏门库晋级管线初版
偏门库首轮覆盖率验收
Avoid 自动沉淀到 rejected/Anti-Book
实战闭环与命中统计首轮 20 局评测
```

下一步最优开发任务：

```text
按 match_eval_20 的真实脱谱失败点扩容 verified 覆盖：优先回扫 0 命中的 balanced/black_advantage 直指变体，在第 6/8/10/12 手白棋点生成候选、验毒、晋级，避免继续让白棋全靠 Rapfi 裸算。
```

当前 `white_offbeat_book.jsonl` 已能被 GUI 和本地桥接默认加载，已有 3 条 verified 偏门线，已满足首轮“至少 3 条”的覆盖目标；确认失败分支也已能自动沉淀到 rejected/Anti-Book。首轮本地自动实战评测已完成：`data/selfplay/match_eval_20.jsonl` 和 `data/reports/match_eval_20.md` 记录了 20 个 balanced/black_advantage 开局局面的对局结果、白方决策来源、Anti-Book 拦截和脱谱 fallback。结果显示这 20 局当前谱库命中为 0、Anti-Book 拦截为 0、白方 188 次全部由 Rapfi fallback，说明这些直指变体尚未被主谱/反谱/偏门库覆盖；下一轮重点不是重新做谱库框架，也不是重新做偏门候选生成器，而是从这些真实脱谱失败点继续扩充经过验毒和多轮确认的低流行安全分支。

## 参考

- Gomocalc / Gomoku Calculator: https://github.com/dhbloo/gomoku-calculator
- Rapfi: https://github.com/dhbloo/rapfi
- Rapfi 论文: https://arxiv.org/abs/2503.13178
- Allis 五子棋先手胜相关论文入口: https://auld.aaai.org/Library/Symposia/Fall/1993/fs93-02-001.php
- RenjuNet 棋谱库: https://gomoku.renju.net/game/
