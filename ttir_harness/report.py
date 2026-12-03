"""Build the user-facing report only from saved evidence."""

from pathlib import Path
from .common import digest, read, write
from .storage import library_path, output_path


def render(run, task, state):
    from .session import ratio

    init = read(run / "init.json")
    env = init["environment"]
    final = state["final"]
    last = read(run / final["record"])
    initial = init["timing"]["median_us"]
    source_record = run / "source_baseline.json"
    original_us = (
        read(source_record)["timing"]["median_us"]["baseline"]
        if source_record.exists()
        else initial["source"]
    )
    t = last["timing"]["median_us"]
    total = ratio(last, "baseline", "candidate")
    pol = task["policy"]
    lines = [
        f"# {task['kernel']} TTIR 优化报告",
        "",
        f"输入 shape 为 **{task['shape']}**，设备为 **{env['device_name']}**。"
        f"最终采用第 {final['selected_round']} 轮（0 代表原样基线）。"
        f"最终独立配对实测 **{total:.4f}×**。",
        "",
        "## 环境与输入",
        "",
        f"- 主机 {env['host']}，系统 {env['system']}，Python {env['python']}，PyTorch {env['torch']}。",
        f"- Triton {env['triton']}，发行构建 {env['compiler_distribution']}，"
        f"target 为 {env['target']}，可见设备 {env['visible']}。",
        f"- 原版源码 [{task['source']}]({task['source']})，入口 {task['kernel']}。"
        f"[冻结副本](original_triton.py) · [启动与参考实现](case_snapshot.py) · [冻结任务](task.json)",
        f"- grid 为 {init['signature']['contract']['grid']}，输入 ABI、后端解析选项、驱动快照、"
        "编译器哈希及导入等价记录见 [init.json](init.json)。",
        f"- [baseline.ttir](baseline.ttir) SHA-256 为 {task['baseline_hash']}。",
        f"- [optimized.ttir](optimized.ttir) SHA-256 为 {state['current_hash']}。",
        "",
        "## 设备耗时",
        "",
        "| 测量 | 对照 µs | 被测 µs | 加速比 |",
        "|---|---:|---:|---:|",
        f"| 初始化，Triton 源码 / 原样 TTIR | {initial['source']:.3f} | {initial['baseline']:.3f} | {ratio(init,'source','baseline'):.4f}× |",
        f"| 最终同轮，原样 TTIR / optimized.ttir | {t['baseline']:.3f} | {t['candidate']:.3f} | {total:.4f}× |",
        f"| 跨时段，首次源码 / 最终 TTIR（描述性比值） | {original_us:.3f} | {t['candidate']:.3f} | {original_us/t['candidate']:.4f}× |",
        "",
        f"每块 {pol['pairs']} 对，目标 {pol['sample_ms']} ms/样本；"
        "先预热，再随机交错。表中时间为各臂中位数，同轮加速比为逐对耗时比的中位数。"
        "基线原样导入后已核对机器码与全部输出。"
        + (
            "计时为预分配缓冲区上的热 graph 设备时间，每图 8 次调用。"
            if init["signature"]["contract"]["repeat_safe"]
            else "每次重置后以设备事件单独计时。"
        )
        + f" [最终配对、A/A 与输出校验]({final['record']})",
        "",
        "## 各轮改动与性能",
        "",
        f"合入要求为两个独立进程均达到 {pol['min_gain']:.1%} 的最小改善，且改善大于各块 A/A 中位绝对噪声的两倍，"
        "至少 75% 的配对优于父版本，A/A 噪声不超过 5%。独立复测使用不同种子。",
        "",
    ]
    if source_record.exists():
        lines[lines.index("## 设备耗时") + 2 : lines.index("## 设备耗时") + 2] = [
            f"TTIR 文件导入前，原版源码单独实测 {original_us:.3f} µs。 [原始记录](source_baseline.json)",
            "",
        ]
    if task.get("case_assumptions"):
        pos = lines.index("## 环境与输入") + 2
        lines[pos:pos] = ["自动生成调用适配器时采用的假设：" + task["case_assumptions"], ""]
    chosen = next((a for a in state["attempts"] if a["index"] == final["selected_round"]), None)
    if chosen and chosen.get("source_port", {}).get("status") == "verified":
        source = run / chosen["path"] / "source_port.py"
        port = read(source.parent / "port.json")
        if "source_sha256" in port and digest(source) != port["source_sha256"]:
            raise ValueError("verified source port digest changed")
        write(run / "optimized_triton.py", source.read_bytes())
        pos = lines.index("## 环境与输入")
        lines[pos:pos] = [
            "[最终采用方法对应的 Triton 源码](optimized_triton.py) · "
            f"[相对父版本的源码改动]({chosen['path']}/source.diff)",
            "",
        ]
    for a in state["attempts"]:
        path = a["path"]
        d = run / path
        m = read(d / "method.json")
        lines += [
            f"### 第 {a['index']} 轮 · {m['name']}",
            "",
            f"来源为 {'Agent 自主分析' if a['phase']=='independent' else '知识库辅助分析'}。"
            f"判定为 **{a['status']}**。",
            "",
            m["hypothesis"],
            "",
            f"机制分析（假设）：{m['mechanism']}",
            "",
            f"可观察到的 IR 变化：{a['ir_before']} → {a['ir_after']}。"
            f" [实际 TTIR 补丁]({path}/change.diff)",
            "",
        ]
        for i, metric in enumerate(a["blocks"]):
            label = ("screen", "confirm")[i]
            ev = read(d / (label + ".json"))
            times = ev["timing"]["median_us"]
            lines += [
                f"- {label} 的父版本 {times['parent']:.3f} µs、候选 {times['candidate']:.3f} µs；"
                f"增量 {metric['marginal']:.4f}×、累计 {metric['cumulative']:.4f}×，"
                f"配对胜率 {metric['win_fraction']:.0%}、A/A 噪声 {metric['aa_noise']:.2%}。"
                f" [原始样本]({path}/{label}.json)"
            ]
        if a["blocks"]:
            observed = read(d / "screen.json")["programs"]
            same = observed["parent"]["binary"] == observed["candidate"]["binary"]
            lines += [
                "",
                (
                    "父子二进制逐字节相同；本轮时间差计作测量波动。"
                    if same
                    else "下游机器码已变化。"
                    + (
                        "两次独立测量均支持该父子改动的增量收益。"
                        if a["status"] == "accepted"
                        else "配对数据未达到预设的稳定增益门槛。"
                    )
                ),
            ]
        if not a["blocks"]:
            lines += [f"诊断：{a['reason'].splitlines()[0]}。[轮次证据]({path}/)"]
        if a["knowledge"]:
            lines += [
                "",
                "参考资料："
                + "、".join(f"[{Path(k['path']).name}]({k['path']})" for k in a["knowledge"]),
            ]
        lines += [
            "",
            f"Triton 源级可表达性：{'可直接改写' if m['source_support']=='yes' else '当前接口无法直接表达'}。{m['source_explanation']}",
        ]
        if (d / "source_port.py").exists():
            port = a.get("source_port", {})
            lines += ["", f"[完整可运行源码]({path}/source_port.py) · [逐行改动]({path}/source.diff)"]
            if port.get("status") == "verified":
                port_data = read(d / "port.json")
                equal = port_data["outputs"]["port"] == port_data["outputs"]["candidate"]
                lines += [
                    "",
                    f"已用同一数据和 oracle 检查源码改写的全部输出。该源码相对父 TTIR "
                    f"{port['gain_vs_parent']:.4f}×，相对冻结基线 {port['gain_vs_baseline']:.4f}×；"
                    f"候选 TTIR 时间 / 源码改写时间 {port['child_vs_port']:.4f}×。"
                    f"两份机器码{'相同' if port['binary_identical'] else '不同'}，"
                    f"该输入的全部输出哈希{'相同' if equal else '存在差异，均通过数值容差'}。 [源码复现实测]({path}/port.json)",
                ]
            else:
                lines += ["", f"源码验证状态：{port.get('status','未执行')}。"]
            patch = (d / "source.diff").read_text()
            if patch and len(patch.splitlines()) <= 85:
                lines += ["", chr(96) * 3 + "diff", patch.rstrip(), chr(96) * 3]
        lines += [""]
    lines += [
        "## 知识沉淀与适用范围",
        "",
        "停止原因：" + final["stop_reason"],
        "",
        "本次证据覆盖冻结的 shape、ABI、测试输入与运行环境。机制解释来自 IR 改动和计时；硬件计数器归因需要另测。",
        "",
        "[逐项知识评估](knowledge_review.md) · [决策链与回退记录](state.json)",
    ]
    if final.get("fallbacks"):
        lines += ["", f"最终复测触发回退：{final['fallbacks']}。"]
    write(run / "report.md", "\n".join(lines) + "\n")


def knowledge_review(run, state):
    task = read(run / "task.json")
    kept = set()
    current = state["current"]
    for a in reversed(state["attempts"]):
        if str(Path(a["path"]) / "candidate.ttir") == current:
            kept.add(a["index"])
            current = a["parent"]
    learned = output_path(library_path(task) / "learned")
    lines = ["# 本轮知识评估", "", "| 轮次 | 建议 | 依据 |", "|---|---|---|"]
    for a in state["attempts"]:
        d = run / a["path"]
        m = read(d / "method.json")
        observations = " / ".join(f"{x['marginal']:.4f}×" for x in a["blocks"]) or "无可用配对"
        review = (
            "建议作为限定适用域的实测案例；最终复测后发布。"
            if a["status"] == "accepted"
            else "保留为本次实验的反例或失败记录，后续尝试应先核对父程序和改变的前提。"
        )
        write(
            d / "knowledge.md",
            f"# {m['name']}\n\n{m['hypothesis']}\n\n{m['mechanism']}\n\n"
            f"本轮状态 {a['status']}，父子配对 {observations}。{review}\n\n"
            f"父 {a['parent_hash']}，子 {a['child_hash']}。[本轮改动](change.diff)\n",
        )
        if a["index"] in kept and state["final"]:
            info = read(run / "init.json")["environment"]
            learned.mkdir(parents=True, exist_ok=True)
            key = digest(str(run) + a["path"] + a["child_hash"])[:16]
            note = learned / (key + ".md")
            content = [
                f"# {m['name']}",
                "",
                f"适用记录：{task['kernel']}，shape {task['shape']}，{info['target']}，"
                f"Triton {info['triton']}。",
                "",
                m["hypothesis"],
                "",
                m["mechanism"],
                "",
                "两轮相对该父版本的配对中位加速比为 "
                + " / ".join(f"{x['marginal']:.4f}×" for x in a["blocks"])
                + "。",
                f"父 SHA-256 {a['parent_hash']}，子 SHA-256 {a['child_hash']}。迁移需要重新验证。",
                "",
                f"[原始证据]({run/a['path']}) · [完整报告]({run/'report.md'})",
            ]
            write(note, "\n".join(content) + "\n")
            decision = f"[加入带范围的实测案例]({note})"
        elif a["index"] in kept:
            decision = "建议收录，待最终独立复测"
        else:
            decision = "留存负结果或回退证据"
        lines.append(
            f"| {a['index']} {a['name']} | {decision} | [{a['status']}]({a['path']}/knowledge.md) |"
        )
    write(run / "knowledge_review.md", "\n".join(lines) + "\n")
