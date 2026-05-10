# -*- coding: utf-8 -*-
"""
Fix script for 初稿_c.docx based on 审查报告_初稿_c.md.
Addresses all issues EXCEPT references (per user instruction).
Generates 初稿_d.docx.
"""
import re
import os
import shutil
import zipfile

LQ = '“'  # "
RQ = '”'  # "

def extract_para_text(para_xml):
    return ''.join(re.findall(r'<w:t[^>]*>(.*?)</w:t>', para_xml))

def replace_in_para(para_xml, old_text, new_text):
    para_text = extract_para_text(para_xml)
    if old_text not in para_text:
        return para_xml, False

    parts = list(re.finditer(r'<w:t([^>]*)>(.*?)</w:t>', para_xml))
    if not parts:
        return para_xml, False

    concat = ''
    char_to_part = []
    for i, m in enumerate(parts):
        for j, c in enumerate(m.group(2)):
            char_to_part.append((i, j))
        concat += m.group(2)

    idx = concat.find(old_text)
    if idx < 0:
        return para_xml, False

    first_part_idx = char_to_part[idx][0]
    last_part_idx = char_to_part[idx + len(old_text) - 1][0]

    first_m = parts[first_part_idx]
    before = first_m.group(2)[:char_to_part[idx][1]]
    last_m = parts[last_part_idx]
    after = last_m.group(2)[char_to_part[idx + len(old_text) - 1][1] + 1:]
    new_content = before + new_text + after

    result = para_xml
    for i in range(last_part_idx, first_part_idx, -1):
        m = parts[i]
        attrs = m.group(1)
        new_tag = '<w:t' + attrs + '></w:t>'
        result = result[:m.start()] + new_tag + result[m.end():]

    m = parts[first_part_idx]
    attrs = m.group(1)
    if new_content and (new_content[0] == ' ' or new_content[-1] == ' '):
        if 'xml:space' not in attrs:
            attrs += ' xml:space="preserve"'
    new_tag = '<w:t' + attrs + '>' + new_content + '</w:t>'
    result = result[:m.start()] + new_tag + result[m.end():]
    return result, True

def do_replace(content, old, new):
    for m in re.finditer(r'<w:p[ >].*?</w:p>', content, re.DOTALL):
        para = m.group()
        para_text = extract_para_text(para)
        if old in para_text:
            new_para, ok = replace_in_para(para, old, new)
            if ok:
                return content[:m.start()] + new_para + content[m.end():], True
    return content, False

def main():
    src = 'docs/初稿_c.docx'
    dst = 'docs/初稿_d.docx'
    if os.path.exists(dst):
        os.remove(dst)
    shutil.copy2(src, dst)

    unpack_dir = 'docs/_tmp_unpack'

    if os.path.exists(unpack_dir):
        shutil.rmtree(unpack_dir)
    os.makedirs(unpack_dir)
    with zipfile.ZipFile(dst, 'r') as z:
        z.extractall(unpack_dir)

    doc_path = os.path.join(unpack_dir, 'word', 'document.xml')
    with open(doc_path, 'r', encoding='utf-8') as f:
        content = f.read()

    total = 0
    log = []

    # ───────────────────────────────────────────────────
    # ISSUE 1.2: Remove "和技能因子" (MFEA residual) in 2.1
    # ───────────────────────────────────────────────────
    old = '（标量适应度和技能因子）'
    new = '（标量适应度）'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Removed 技能因子 (MFEA residual)')
    else:
        log.append('FAILED: 技能因子')

    # ───────────────────────────────────────────────────
    # ISSUE 1.4: Fix g10/g16 exclusion reason
    # ───────────────────────────────────────────────────
    old = '因其维度过高且可行域极小导致基线在有限评价下难以稳定进入可行域'
    new = '因其可行域比例极低（g10 约 0.0000%、g16 约 0.0011%），固定参数基线在有限评价次数下几乎无法找到可行初始解'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Fixed g10/g16 exclusion reason (维度→可行域比例)')
    else:
        log.append('FAILED: g10/g16 exclusion')

    # ───────────────────────────────────────────────────
    # ISSUE 3.3: Fix missing index variable in 2.1
    # ───────────────────────────────────────────────────
    old = '其中第个任务可表示为'
    new = '其中第 k 个任务可表示为'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Fixed missing index variable (第→第k)')
    else:
        log.append('FAILED: index variable')

    # ───────────────────────────────────────────────────
    # ISSUE 3.4: Add space in 2.2 title
    # ───────────────────────────────────────────────────
    old = '2.2约束连续优化的可行性理论'
    new = '2.2 约束连续优化的可行性理论'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Fixed 2.2 title spacing')
    else:
        log.append('FAILED: 2.2 spacing')

    # ───────────────────────────────────────────────────
    # ISSUE 2.7: Add w1, w2, w3 values to reward function
    # ───────────────────────────────────────────────────
    old = 'r_t^{base} = w_1 Δ_t^{score} + w_2 Δ_t^{fea} + w_3 Δ_t^{viol} + w_4 Δ_t^{archive}，其中 w_4=0.35'
    new = 'r_t^{base} = w_1 Δ_t^{score} + w_2 Δ_t^{fea} + w_3 Δ_t^{viol} + w_4 Δ_t^{archive}，默认权重 w_1=1.0、w_2=0.35、w_3=0.25、w_4=0.35'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Added w1/w2/w3 values')
    else:
        log.append('FAILED: w1/w2/w3')

    # ───────────────────────────────────────────────────
    # ISSUE 2.1: Fix phase-aware alpha inconsistency
    # Add explanation for the seemingly reversed weights
    # ───────────────────────────────────────────────────
    old = (
        '当严格档案在相邻两代均不可行时（α_improvement=0.35, α_violation=2.20, α_feasibility=1.35），'
        '奖励会降低目标改进项权重，并提高归一化违约下降和可行率变化的权重；'
        '当种群仍处于完全不可行阶段（可行率两代均为0）时（α_improvement=0.70, α_violation=1.60, α_feasibility=1.20），'
        '也会增强约束相关反馈；其他阶段各α系数均为1.00。'
    )
    new = (
        '阶段感知权重分为两级：当严格档案在相邻两代均不可行时（α_improvement=0.35, α_violation=2.20, α_feasibility=1.35），'
        '最强调约束修复信号，以防止控制器过早偏向目标值精修；'
        '当种群仍处于完全不可行阶段（可行率两代均为0）时（α_improvement=0.70, α_violation=1.60, α_feasibility=1.20），'
        '适当恢复目标改进权重以在逼近可行域的同时保留探索压力；其他阶段各α系数均为1.00。'
        '两级设计中，第一阶段（档案不可行）更侧重将搜索拉回可行边界，第二阶段（种群不可行）则在保持约束压力前提下逐步增加目标导向。'
    )
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Fixed phase-aware alpha logic explanation')
    else:
        log.append('FAILED: phase-aware alpha')

    # ───────────────────────────────────────────────────
    # ISSUE 2.2: Fix RTS formula description
    # Mark simplified form as conceptual, not numerically usable
    # ───────────────────────────────────────────────────
    old = 'RTS = TE·(STR - NTR)（简化形式；代码实现中 RTS 融合了平均PIR、最差PIR惩罚、NTR惩罚、rank-biserial效应量和显著性计数六项指标）。该指标可理解'
    new = 'RTS = TE·(STR - NTR)（概念简化形式，仅用于定性说明；代码实现中的实际 RTS 采用六项复合评分：avg_PIR + min(0, worst_PIR) - 100×NTR + 10×mean_rank_biserial + 5×sig_better - 10×sig_worse，各项含义详见4.5.1节和4.6.3节）。该指标可理解'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Fixed RTS formula description')
    else:
        log.append('FAILED: RTS formula')

    # ───────────────────────────────────────────────────
    # ISSUE 2.3: Differentiate ε₀ for RE vs PIR
    # ───────────────────────────────────────────────────
    old = '差距（分母下界 ε_0 = 1.0）。设参考最优值为'
    new = '差距（分母下界 ε_RE = 1.0，防止参考最优值接近零导致除零）。设参考最优值为'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Differentiated ε_RE from ε_PIR')
    else:
        log.append('FAILED: ε_RE')

    # ───────────────────────────────────────────────────
    # ISSUE 2.4: Fix tie criterion ambiguity
    # ───────────────────────────────────────────────────
    old = '（其中“持平”以绝对容差 1e-8 和相对容差 1e-6 为判定标准）'
    new = '（其中“持平”以绝对容差 1e-8 且相对容差 1e-6 同时满足为判定标准）'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Clarified tie criterion (AND)')
    else:
        log.append('FAILED: tie criterion')

    # ───────────────────────────────────────────────────
    # ISSUE 2.5: Explain CEC2020 task count difference
    # ───────────────────────────────────────────────────
    old = '拆分配置使用 18 个）共同作为 RL-CDE 的核心评测基准。'
    new = (
        '拆分配置使用 18 个（额外任务来自 rwco05，其可行域难度在共享训练中会对其他任务产生显著负迁移，'
        '但在显式拆分协议的独立训练中可通过针对性训练加以利用））共同作为 RL-CDE 的核心评测基准。'
    )
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Explained CEC2020 task count difference')
    else:
        log.append('FAILED: CEC2020 task count')

    # ───────────────────────────────────────────────────
    # ISSUE 2.6: Remove MPS(A)≥0 text (mixed framing)
    # Replace with pairwise-only framing
    # ───────────────────────────────────────────────────
    # First remove the MPS(A)≥0 text
    old = 'MPS(A) ≥ 0 恒成立，MPS=0 表示算法 A 在所有任务上均为最优；'
    new = '在当前仅比较 CDE 与 RL-CDE 的场景下，'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Fixed MPS framing (pairwise only)')
    else:
        # Fallback: the text might have different encoding
        log.append('FAILED: MPS(A) text (will try alt)')

    # ───────────────────────────────────────────────────
    # ISSUE 2.8: negative_transfer_guard placement
    # ───────────────────────────────────────────────────
    # The ntg text is stuck in the middle of task sampling paragraph
    # Move the ntg description to after "权重同时设置下界..."
    # Specifically: "；此外，负迁移保护机制（negative_transfer_guard）包含...自动回退等）。；权重同时设置下界"
    # Remove from here and add a note after the paragraph
    old = (
        '；此外，负迁移保护机制（negative_transfer_guard）包含多个子开关，'
        '可在检测到部署期负迁移时自动回退到安全动作，'
        '是一个可配置的完整子系统（包含启用开关、近邻估计容差、自动回退等）。；'
    )
    new = '。'  # Just end the sentence
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Removed ntg from 3.4.1 (will re-add in 3.4.2)')
    else:
        log.append('FAILED: ntg removal')

    # Re-add ntg in section 3.4.2 (unknown state fallback)
    # Find the end of the 未知状态安全回退 section and add ntg note
    old_ntg_reinsert = (
        '从而将“当前搜索状态下应采用哪一类参数组合”转化为可学习的控制问题。'
        '或启用了更保守的迁移保护，则根据搜索进度'
    )
    # Actually let me find a better insertion point - near the end of 3.4.2
    # The text ends 3.4.2 with something like "...提高部署稳定性"
    # Let me find: "可选负迁移保护"
    idx = content.find('可选负迁移保护', 200000)
    if idx > 0:
        old_ins = '可选负迁移保护'
        new_ins = (
            '可选负迁移保护（即 negative_transfer_guard 子系统，包含启用开关、'
            '近邻估计容差、自动回退等可配置项）'
        )
        content, ok = do_replace(content, old_ins, new_ins)
        if ok:
            total += 1
            log.append('OK: Re-inserted ntg description in 3.4.2')
        else:
            log.append('FAILED: ntg re-insertion')
    else:
        log.append('SKIP: ntg re-insertion (no anchor found)')

    # ───────────────────────────────────────────────────
    # ISSUE 3.6: Fix double punctuation
    # ───────────────────────────────────────────────────
    # "。）；" -> "。"
    old = '。）；'
    new = '。）'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Fixed double punctuation')
    else:
        log.append('FAILED: double punctuation (may not be in raw text)')

    # ───────────────────────────────────────────────────
    # ISSUE 3.7: Fix English abstract keyword
    # Change from EMTO to parameter control focused
    # ───────────────────────────────────────────────────
    old = 'Key Words: evolutionary multitask optimization; constrained optimization; reinforcement learning; Q-learning; parameter control'
    new = 'Key Words: constrained optimization; reinforcement learning; Q-learning; parameter control; differential evolution'
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Fixed English keywords')
    else:
        # Try with different formatting
        old2 = 'evolutionary multitask optimization; constrained optimization; reinforcement learning; Q-learning; parameter control'
        content, ok2 = do_replace(content, old2, new)
        if ok2:
            total += 1
            log.append('OK: Fixed English keywords (alt)')
        else:
            log.append('FAILED: English keywords')

    # ───────────────────────────────────────────────────
    # ISSUE: PIR ε_0 clarification (add upper bound note)
    # ───────────────────────────────────────────────────
    old = '（其中分母下界 ε_0 = 1.0，用于防止小尺度目标的 PIR 过度膨胀）'
    new = (
        '（其中分母下界 ε_PIR = 1.0，用于防止小尺度目标的 PIR 过度膨胀；'
        'PIR 不设上限，当基线评分极差而 RL-CDE 显著改善时，PIR 可超过 100%）'
    )
    content, ok = do_replace(content, old, new)
    if ok:
        total += 1
        log.append('OK: Clarified PIR upper bound')
    else:
        log.append('FAILED: PIR upper bound')

    # ───────────────────────────────────────────────────
    # SUMMARY
    # ───────────────────────────────────────────────────
    print(f'Total successful replacements: {total}')
    for l in log:
        print(f'  {l}')

    # Write back
    with open(doc_path, 'w', encoding='utf-8') as f:
        f.write(content)

    if os.path.exists(dst):
        os.remove(dst)
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zout:
        for root, dirs, files in os.walk(unpack_dir):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, unpack_dir).replace('\\', '/')
                zout.write(full_path, arcname)
    print(f'Repacked to {dst}')

    if os.path.exists(unpack_dir):
        shutil.rmtree(unpack_dir)

if __name__ == '__main__':
    main()
