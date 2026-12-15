# 参数规模与结构化解码实验

远程机器：`ssh mkt26`。工作区：`/data/lishen/projects/chord-harmony-study`。
训练与调参使用 Hooktheory TRAIN / VALID；配置冻结后才评测 TEST。
完整实验约束见 [PROTOCOL.md](PROTOCOL.md)。
两项研究已完成，最终选择与限制集中在 [研究报告](../results/capacity-study/REPORT.md)。

## 可复现命令

在项目根目录，安装 `requirements.txt` 后运行：

```sh
python -m experiments.study.train --width 48 --seed 42 --epochs 24
python -m experiments.study.train --arch structured --width 48 --seed 42 --epochs 24
python -m experiments.study.train --arch structured_rhythm --width 48 --seed 42 --epochs 24
```

参数规模分别为 209,295 / 815,991 / 1,820,703 / 3,223,431 /
5,725,159 / 8,940,615，对应宽度 24 / 48 / 72 / 96 / 128 / 160；另做宽度 256、22,795,623 参数上界检查。
新模型在同宽度基础上增加一个很小的变化预测头；宽度 48 为 823,288 个参数。
模型输入的音高维度共享参数，始终保持十二音移调等变。

```sh
python -m experiments.study.tune \
  --checkpoint runs/study/structured_d48_s42/best.pt \
  --out-dir runs/study/structured_d48_s42/calibration
python -m experiments.study.evaluate \
  --checkpoint runs/study/structured_d48_s42/best.pt \
  --split valid --config runs/study/structured_d48_s42/calibration/decoder.json \
  --out results/structured_valid.json
python -m experiments.study.summarize --plot
```

`--local` 关闭全局路径搜索，可检验改进是否来自解码。
只有选定模型、解码配置与比较方案后，才将评测命令的 `valid` 改为 `test`。

## 数据时钟

Hooktheory 的 beat 是拍号分母表示的谱面拍，MIDI 的 beat 是四分音符。
6/8 中两者相差两倍。新实验在数据集原生时钟上重新构造节拍特征，
MIDI 推理先换算到这个时钟，输出再映射回原来的 tick；支持中途改变拍号。
旧模型基线保留原输入，与新模型使用相同时间轴上的参考和弦评分。

另设 `quarter` 实验：统一为每个四分音符八个旋律帧，将八个有序帧打包成一个
编码器 token，再展开成四个和弦决策。这样把一小节 6/4 改写成两小节 6/8 时，
物理时间和旋律序列长度保持一致；小节与重音特征仍按各自记谱计算。
训练片段最多 1024 帧，对应 4/4 实验相同的 128 个四分音符上下文。
所有选择和评分均投影回原数据的谱面拍网格，保证指标及边界容差可比。

```sh
python -m experiments.study.train --arch quarter --width 48 --seed 42 --epochs 24
python -m experiments.study.train --arch quarter --width 96 --seed 42 --epochs 24
```

## 结构化模型

旋律经过 EquiHarm 的双向等变编码器和一次全遮蔽解码，输出 313 类和弦概率、
调性、低音、标注起音和独立的实际变化概率。变化监督只比较相邻和弦标签，
同一和弦再次弹奏单独处理。另加根音辅助损失，在不同和弦类型之间共享根音证据。

全局路径搜索联合考虑逐帧和弦分数、变化概率、TRAIN 估计的相对根音与和弦类型转移，
以及可选的旋律和弦音证据。后两者权重只在 VALID 上校准。
还会检验软调性条件先验：用旋律预测的全部调性概率对 TRAIN 的相对和弦频率求边际，
避免硬定调带来的错误。所有先验权重均可为零。
候选集合取整首曲子各帧前六名的并集，允许一个和弦跨过局部经过音；
在候选集合内做精确 Viterbi。没有强制固定几拍换和弦。

`structured_rhythm` 以 50% 概率把符合条件的 TRAIN 六拍子片段改写为 6/8，
保留谱面拍下的音符、和弦、小节位置，重新计算拍号和重音特征。
真实训练 6/8 只有 27 段，VALID 只有 3 段；另外在 VALID 六拍子片段上做合成拍号迁移，
检验表示稳健性，并把这一结果与真实 6/8 泛化证据分开报告。

## 结果文件

训练期间每个运行生成 `meta.json`、`history.json`、`best.pt` 和供断点恢复的 `last.pt`。
最终已删去过程检查点，只保留历史、完整指标及选中模型的推理包、解码配置和 TRAIN 先验。
`history.json` 同时记录全遮蔽 EMA 的固定 TRAIN 子集与 VALID 子集损失；
训练中的部分遮蔽损失不用于计算泛化差距。

统一评测额外报告实际和弦变化的严格 / 容差 F1、转位低音准确率，
以及 6/8、3/4、4/4 子集；与把重复弹奏也算进去的标注起音 F1 分开。
置信区间按艺人整组配对重采样，避免把同一艺人的片段当成独立样本。

## 统一试听

当前已生成的 [本地试听页](../../outputs/harmony-study/listen.html) 提供 8 首旋律的
音频与小节对齐时间轴。切换模型保留播放位置，起音短线与连续和弦区域分别显示。
候选阶段会明确标注尚未冻结；最终模型选定后重新生成对应音轨和页面。

```sh
python -m experiments.study.qualitative --bundle checkpoints/equiharm-structured \
  --capacity-checkpoint checkpoints/equiharm-capacity/model.pt --include-baselines \
  data/珠玉.mid data/DD.mid data/F.mid data/F_C.mid data/hate.mid data/seeyou.mid \
  data/靛色.mid data/我去看看南三装修得怎么样了.mid
python -m experiments.study.render --soundfont /path/to/piano.sf2 \
  --out-dir outputs/harmony-study/audio outputs/harmony-study/*.mid
python -m experiments.study.listen --require-audio
python -m experiments.study.check_audio
```

渲染需要 `fluidsynth` 与 `ffmpeg`。所有模型共用同一声库、力度和 DP 配器。
`qualitative` 更新已有模型的记录，保留未重跑的基线记录，因此换最终模型时可以省去
`--include-baselines`。页面直接打开即可使用，不依赖服务器。最终冻结后给 `listen`
增加 `--final`，同时更新页面状态。

页面逻辑的可选 DOM 检查：

```sh
npm install --prefix cache/study/listen-check jsdom --no-audit --no-fund
node experiments/study/check_listening.cjs
```

DOM 检查模拟媒体加载，不代表浏览器视觉检查或实际听感评审；音频检查独立验证
采样率、声道、时长、峰值和原始 MIDI 结束位置。

## 最终选择与推理

容量路线采用宽度 96、seed 17、epoch 16，3,223,431 参数。
融合路线采用三个 Structured 96 种子的固定等权集成，9,741,720 参数。
没有用 TEST 改选模型。最终训练历史和逐曲指标在 `experiments/results/capacity-study`。

```sh
python scripts/harmonize_capacity.py data/珠玉.mid --output outputs/珠玉_容量.mid
python scripts/harmonize_structured.py data/珠玉.mid --output outputs/珠玉_融合.mid
python -m experiments.study.evaluate --checkpoint checkpoints/equiharm-capacity/model.pt \
  --split test --decoding advanced --steps 16 --batch-size 8 --out /tmp/capacity_test.json
python -m experiments.study.evaluate --checkpoint checkpoints/equiharm-structured/model.pt \
  --split test --config checkpoints/equiharm-structured/decoder.json \
  --batch-size 8 --out /tmp/structured_test.json
```

两个 MIDI 命令默认 CPU，可加 `--device cuda`，多轨可用 `--track`。
完整和弦准确率评价和弦标签，低音另计；转位和《珠玉》结尾仍有不足。
最终融合模型优先质量，CPU 速度明显慢于 Adaptive。

原 Adaptive 展开目录属于可再生缓存，最终整理时删除。复现基线或 CPU 比较前，
把用户提供的原归档直接展开到 `cache/study/adaptive_baseline`：

```sh
python -m zipfile -e "/path/to/Chord-Arranger-adaptive.zip" cache/study/adaptive_baseline
python -m experiments.study.adaptive_baseline --split test --out /tmp/adaptive_test.json
python -m experiments.study.ensemble_baseline --split test --out /tmp/equiharm_original_test.json
```

原五个 EquiHarm 权重仍在 `checkpoints/equiharm`。非选中的新模型需要按保留配置重新训练；
本次未保留它们的过程权重。原 TEST 在之前比较中已被查看，这次结果不应称为全新留出证据。
