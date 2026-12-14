# 给旋律配和弦

把单声部旋律 MIDI 交给模型。模型会推断和弦及起止时间，在原有轨道之后加入 `Harmony` 钢琴轨。每个和弦起点都有文字标记，JSON 使用 MIDI tick 记录起止时间。推理在 CPU 上完成，运行时只读取本地权重和输入 MIDI。

## 本地使用

在含 `arranger/` 和 `checkpoints/` 的目录运行。已用 Python 3.12 验证。

```sh
python -m pip install -r arranger/requirements.txt
python -m arranger melody.mid -o result.mid --json chords.json
```

省略 `-o` 时，结果保存在源文件旁的 `melody_arranged.mid`。默认选择首个带非鼓组音符的音轨。用 `--track 1` 指定第二轨。全部原轨都会保留，输入已有伴奏时，请在宿主软件中静音原伴奏。输出路径存在时会覆盖该文件，输入与 MIDI 输出不能同名。

## 控制换和弦的位置

```sh
python -m arranger melody.mid --rhythm compound -o grouped.mid
python -m arranger melody.mid --rhythm bar -o downbeats.mid
python -m arranger melody.mid --rhythm adaptive -o adaptive.mid
```

| `--rhythm` | 允许换和弦的位置 |
| --- | --- |
| `free`（默认） | 每帧都可换，保留模型预测的切分。原版评测使用此模式。 |
| `compound` | 在 6/8、9/8、12/8 中每三个八分音符为一组，只允许在组首换和弦。其他拍号仍自由选择。 |
| `bar` | 只允许在小节开头换和弦，适合让和声跨过小节内的旋律起伏。 |
| `adaptive` | 对 6/8 旋律估计相邻两个小节是否适合合起来分析。分组后仍能在组内换和弦。 |

在 Python 中向 `arrange` 或 `harmonize` 传入 `rhythm="adaptive"` 等参数即可。`compound` 和 `bar` 在 Viterbi 解码时限制换和弦的位置，和弦类型变化和静默的起止也受限制。拍号变更处重新开始分组。遇到弱起、切分或 MIDI 小节线未对齐时可用 `free`。

`adaptive` 只处理单一 6/8 拍号、至少四个小节且至少八个音符的输入。它使用起音和时值统计选择分析尺度。证据不足时结果与 `free` 相同。分组时两小节共用一个六步分析窗口，持续和弦每两小节重弹，原轨道和速度不变。该模式针对短小节记谱，原生 6/8 测试样本较少，暂时不默认开启。

## Python 接口

也可以在 Python 中调用 `from arranger.midi import arrange`，再执行 `chords = arrange('melody.mid', 'result.mid')`。如果直接输入音符，可调用 `arranger.decode.harmonize(notes, meters, frames)`。`notes` 按时间排列，每个音符使用 `onset`、`offset`、`pitch_class` 和 `octave`，后两者分别等于 MIDI 音高对 12 的余数和整除结果。`meters` 使用 `beat`、`beats_per_bar` 和 `beat_unit` 表示拍号变更，首项从第 0 拍开始。时间以谱面拍号分母为单位，6/8 中一拍为一个八分音符。每拍 4 帧，`frames` 为总帧数。返回 `(起始帧, 结束帧, 根音音级, 类型索引)` 列表。结束帧不含在和弦内，静默时段略去。用 `arranger.decode.symbol(root, quality)` 得到和弦名。

## 使用范围

- 支持同步的 Type 0 和 Type 1 MIDI。建议输入规整的单声部旋律，保持小节重拍与 MIDI 网格对齐。同一时刻的叠音只分析最高音。原始音符和速度变化保留。
- 训练时使用音符、节拍和片段长度作为输入。移调的坐标原点由旋律推断。模型支持 19 种可发声和弦类型和无和弦状态，罕见的其他类型只作训练类别。伴奏低音采用根音，钢琴上声部尽量减少移动。谱面转位、复杂延伸音、风格化织体和人声录音转谱不在输出范围内。
- 新旋律可以有多种合理配法。测试分数衡量模型复现语料中那一种和声的能力。密集半音、自由速度、很短的片段及跨调旋律更容易出现不合预期的和弦。
