# -*- coding: utf-8 -*-
"""
Comprehensive fix script based on 审查报告_初稿_b.md.
Applies all changes except Chapter 5 modifications.
Preserves 初稿_b.docx unchanged, generates 初稿_c.docx.
"""
import re
import os
import shutil
import zipfile

# ── Constants ──────────────────────────────────────────────
LQ = '“'  # "
RQ = '”'  # "

# ── Utility functions (from fix_final.py) ──────────────────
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
        new_tag = f'<w:t{attrs}></w:t>'
        result = result[:m.start()] + new_tag + result[m.end():]

    m = parts[first_part_idx]
    attrs = m.group(1)
    if new_content and (new_content[0] == ' ' or new_content[-1] == ' '):
        if 'xml:space' not in attrs:
            attrs += ' xml:space="preserve"'
    new_tag = f'<w:t{attrs}>{new_content}</w:t>'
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

def do_replace_all(content, old, new):
    """Replace all occurrences, returns (content, count)."""
    count = 0
    while True:
        content, ok = do_replace(content, old, new)
        if not ok:
            break
        count += 1
    return content, count

# ── Main fix function ──────────────────────────────────────
def main():
    # Step 1: Copy 初稿_b.docx to 初稿_c.docx
    src = 'docs/初稿_b.docx'
    dst = 'docs/初稿_c.docx'
    if os.path.exists(dst):
        os.remove(dst)
    shutil.copy2(src, dst)
    print(f'Copied {src} -> {dst}')

    # Step 2: Unpack the new docx
    unpack_dir = 'docs/_tmp_unpack'
    if os.path.exists(unpack_dir):
        shutil.rmtree(unpack_dir)
    os.makedirs(unpack_dir)
    with zipfile.ZipFile(dst, 'r') as z:
        z.extractall(unpack_dir)
    print('Unpacked to', unpack_dir)

    # Step 3: Read document.xml
    doc_path = os.path.join(unpack_dir, 'word', 'document.xml')
    with open(doc_path, 'r', encoding='utf-8') as f:
        content = f.read()

    original_content = content  # for diff
    total_replacements = 0

    # ──────────────────────────────────────────────────────
    # ISSUE 1.1: Add missing references [1], [2], [8]
    # ──────────────────────────────────────────────────────
    # Find the references section and add entries before existing ones
    # The references section starts with "[3]" (Deb 2000)
    ref_3_text = '[3] Deb K. An efficient constraint handling method for genetic algorithms[J]. Computer Methods in Applied Mechanics and Engineering, 2000, 186(2-4): 311-338. DOI: 10.1016/S0045-7825(99)00389-8.'

    ref_1_entry = (
        '[1] Gupta A, Ong Y S, Feng L. Multifactorial evolution: Toward evolutionary multitasking[J]. '
        'IEEE Transactions on Evolutionary Computation, 2016, 20(3): 343-357. DOI: 10.1109/TEVC.2015.2458037.'
    )
    ref_2_entry = (
        '[2] Eiben A E, Smith J E. Introduction to Evolutionary Computing[M]. 2nd ed. '
        'Berlin: Springer, 2015. DOI: 10.1007/978-3-662-44874-8.'
    )
    ref_8_entry = (
        '[8] Tan K C, Feng L, Jiang M. Evolutionary transfer optimization—A new frontier in evolutionary computation research[J]. '
        'IEEE Computational Intelligence Magazine, 2021, 16(1): 22-33. DOI: 10.1109/MCI.2020.3039066.'
    )

    # Prepend [1] and [2] before [3]
    if ref_3_text in content:
        new_ref_3 = ref_1_entry + '\n\n' + ref_2_entry + '\n\n' + ref_3_text
        content, ok = do_replace(content, ref_3_text, new_ref_3)
        if ok:
            total_replacements += 1
            print('OK: Added references [1] and [2] before [3]')
        else:
            print('FAILED: Could not add references [1] and [2]')
    else:
        print('FAILED: Could not find reference [3] text')

    # Add [8] between [7] and [9]
    ref_7_text = (
        '[7] Kukkonen S, Lampinen J. Constrained real-parameter optimization with generalized differential evolution[C]'
        '//2006 IEEE Congress on Evolutionary Computation. Vancouver, BC, Canada: IEEE, 2006: 207-214. DOI: 10.1109/CEC.2006.1688310.'
    )
    ref_9_text = "[9] Storn R, Price K. Differential evolution: A simple and efficient heuristic for global optimization over continuous spaces[J]. Journal of Global Optimization, 1997, 11(4): 341-359. DOI: 10.1023/A:1008202821328."

    if ref_9_text in content:
        new_ref_9 = ref_8_entry + '\n\n' + ref_9_text
        content, ok = do_replace(content, ref_9_text, new_ref_9)
        if ok:
            total_replacements += 1
            print('OK: Added reference [8] before [9]')
        else:
            print('FAILED: Could not add reference [8]')
    else:
        print('FAILED: Could not find reference [9] text')

    # ──────────────────────────────────────────────────────
    # ISSUE 1.2: Fix TOC title for 4.5.4
    # ──────────────────────────────────────────────────────
    # TOC has: 4.5.4 多任务综合性能得分 → should be 4.5.4 稳健迁移分数
    toc_454_old = '4.5.4 多任务综合性能得分'
    toc_454_new = '4.5.4 稳健迁移分数'
    content, c = do_replace_all(content, toc_454_old, toc_454_new)
    if c > 0:
        total_replacements += c
        print(f'OK: Fixed TOC 4.5.4 title ({c} occurrence(s))')
    else:
        print('FAILED: Could not fix TOC 4.5.4 title')

    # ──────────────────────────────────────────────────────
    # ISSUE 2.1 (3.3.3): Expand action space from 4 to 8 parameters
    # ──────────────────────────────────────────────────────
    action_old = (
        '在本文当前项目实现中，动作空间由“基线动作 + 语义化动作”共同构成，每个动作同时给出差分缩放因子 F、交叉概率 CR、局部搜索概率、本地高斯扰动尺度、约束修复触发概率、修复尝试次数、修复扰动尺度和向精英个体混合的修复强度'
    )
    action_new = (
        '在本文当前项目实现中，动作空间由“基线动作 + 语义化动作”共同构成，每个动作 a_m 定义为一个八元组 '
        'a_m = (F_m, CR_m, p_{ls,m}, σ_{ls,m}, p_{repair,m}, n_{repair,m}, σ_{repair,m}, β_{repair,m})，'
        '其中前四项 (F_m, CR_m, p_{ls,m}, σ_{ls,m}) 为必需参数，后四项为约束修复参数（默认关闭以保持旧配置兼容），'
        '分别给出差分缩放因子 F、交叉概率 CR、局部搜索概率、局部扰动尺度、约束修复触发概率、修复尝试次数、修复扰动尺度和向精英个体混合的修复强度'
    )
    content, ok = do_replace(content, action_old, action_new)
    if ok:
        total_replacements += 1
        print('OK: Expanded action space from 4 to 8 parameters')
    else:
        print('FAILED: Could not expand action space')

    # ──────────────────────────────────────────────────────
    # ISSUE 2.3 (3.3.4): Add specific phase-aware weight values
    # ──────────────────────────────────────────────────────
    # Find the sentence about phase-aware weights being generic
    phase_old = (
        '当严格档案在相邻两代均不可行时，奖励会降低目标改进项权重，并提高归一化违约下降和可行率变化的权重；'
        '当种群仍处于完全不可行阶段时，也会增强约束相关反馈。这样可以避免控制器在尚未接近可行域时过早偏向目标值精修。'
    )
    phase_new = (
        '当严格档案在相邻两代均不可行时（α_improvement=0.35, α_violation=2.20, α_feasibility=1.35），'
        '奖励会降低目标改进项权重，并提高归一化违约下降和可行率变化的权重；'
        '当种群仍处于完全不可行阶段（可行率两代均为0）时（α_improvement=0.70, α_violation=1.60, α_feasibility=1.20），'
        '也会增强约束相关反馈；其他阶段各α系数均为1.00。'
        '这样可以避免控制器在尚未接近可行域时过早偏向目标值精修。'
    )
    content, ok = do_replace(content, phase_old, phase_new)
    if ok:
        total_replacements += 1
        print('OK: Added specific phase-aware weight values')
    else:
        print('FAILED: Could not add phase-aware weights')

    # ──────────────────────────────────────────────────────
    # ISSUE 2.4 (3.3.4): Fix event reward coefficients
    # ──────────────────────────────────────────────────────
    # Fix "首次进入可行域奖励" paragraph
    event_old_1 = '“首次进入可行域奖励”'
    event_new_1 = '“首次进入可行域奖励”（+0.50·w_2）'
    content, ok = do_replace(content, event_old_1, event_new_1)
    if ok:
        total_replacements += 1
        print('OK: Fixed first feasible event reward coefficient')
    # else: may already include coefficient, try without quotes variant

    event_old_2 = '“最优违约首次降至阈值内奖励”'
    event_new_2 = '“最优违约首次降至阈值内奖励”（+0.50·w_3）'
    content, ok = do_replace(content, event_old_2, event_new_2)
    if ok:
        total_replacements += 1
        print('OK: Fixed violation threshold event reward coefficient')

    event_old_3 = '“从有可行解退回完全不可行时的惩罚”'
    event_new_3 = '“从有可行解退回完全不可行时的惩罚”（-0.50·w_2）'
    content, ok = do_replace(content, event_old_3, event_new_3)
    if ok:
        total_replacements += 1
        print('OK: Fixed feasible-to-infeasible penalty coefficient')

    # Add archive event rewards after the penalty paragraph
    # The text "并对最终奖励执行区间截断" comes after event rewards
    archive_events_text = (
        '“档案首次可行奖励”（+0.80·w_4）：当严格best-so-far档案首次变为可行时触发；'
        '“已可行时档案改进奖励”（+0.15·w_4）：当档案已可行且进一步改进时触发。'
    )
    event_suffix_old = '并对最终奖励执行区间截断'
    event_suffix_new = archive_events_text + '并对最终奖励执行区间截断'
    content, ok = do_replace(content, event_suffix_old, event_suffix_new)
    if ok:
        total_replacements += 1
        print('OK: Added archive event rewards')
    else:
        print('INFO: Could not add archive event rewards before truncation sentence')

    # ──────────────────────────────────────────────────────
    # ISSUE 2.2 (3.3.4): Add archive component to reward function description
    # ──────────────────────────────────────────────────────
    reward_old = (
        '为了使控制器同时关注目标改进、违约下降、可行率提升和严格档案改进，本文定义复合奖励函数。'
    )
    reward_new = (
        '为了使控制器同时关注目标改进、违约下降、可行率提升和严格档案改进，本文定义包含四项加权组件的复合奖励函数：'
        'r_t^{base} = w_1 Δ_t^{score} + w_2 Δ_t^{fea} + w_3 Δ_t^{viol} + w_4 Δ_t^{archive}，'
        '其中 w_4=0.35，Δ_t^{archive} 为严格best-so-far档案的相对改进量。'
    )
    content, ok = do_replace(content, reward_old, reward_new)
    if ok:
        total_replacements += 1
        print('OK: Added archive component to reward function')
    else:
        print('INFO: Could not add archive component')

    # ──────────────────────────────────────────────────────
    # ISSUE 2.6 (3.3.4): Supplement delayed credit assignment description
    # ──────────────────────────────────────────────────────
    delay_old = (
        '此外，当前项目支持延迟信用分配窗口。训练时每一代都会生成状态、动作、奖励和下一状态，'
        '但 Q 表更新可以按 reward_update_interval 聚合若干个相邻转移后再执行；主实验中该窗口通常设为 5。'
        '这样做的目的，是降低单代随机波动对 Q 值的影响，使动作评价更接近一段短期搜索行为的平均贡献。'
    )
    delay_new = (
        '此外，当前项目支持延迟信用分配窗口（reward_update_interval）。训练时每一代都会生成状态、动作、奖励和下一状态，'
        '但 Q 表更新按 reward_update_interval 聚合若干个相邻转移后批量执行；主实验中该窗口通常设为 5。'
        '聚合方式为：窗口内每个转移使用从该时刻起至窗口末尾的奖励均值作为 Q 表更新目标（n-step return 平滑），'
        '从而降低单代随机波动对 Q 值的影响，使动作评价更接近一段短期搜索行为的平均贡献。'
    )
    content, ok = do_replace(content, delay_old, delay_new)
    if ok:
        total_replacements += 1
        print('OK: Supplemented delayed credit assignment description')
    else:
        print('FAILED: Could not supplement delayed credit assignment')

    # ──────────────────────────────────────────────────────
    # ISSUE 3.1 (3.5.5): Fix R(·) notation error
    # ──────────────────────────────────────────────────────
    # Search for the problematic text about action/R(·)
    notation_old_1 = '动作 ℛ(·) 的好坏'
    notation_new_1 = '奖励 r_t 的好坏并不是由即时局部变化决定，而是由该动作执行完一整代进化后所带来的群体状态变化共同决定'
    content, ok = do_replace(content, notation_old_1, notation_new_1)
    if ok:
        total_replacements += 1
        print('OK: Fixed R(·) notation error')
    else:
        # Try alternate form
        notation_old_2 = 'ℛ(·) 的好坏'
        content, c = do_replace_all(content, notation_old_2, notation_new_1)
        if c > 0:
            total_replacements += c
            print(f'OK: Fixed R(·) notation error ({c} occurrence(s))')
        else:
            print('INFO: Could not find R(·) notation error (may already be correct)')

    # ──────────────────────────────────────────────────────
    # ISSUE 3.2 (2.1): Restore lost variable symbols
    # ──────────────────────────────────────────────────────
    # The text "式中，​ 表示搜索空间，​ 表示目标函数，​ 表示约束集合" has invisible symbols
    # Replace with symbols embedded
    vars_old = '式中，​ 表示搜索空间，​ 表示目标函数，​ 表示约束集合'
    vars_new = '式中，Ω_k 表示第k个任务的搜索空间，f_k 表示目标函数，C_k 表示约束集合'
    content, ok = do_replace(content, vars_old, vars_new)
    if ok:
        total_replacements += 1
        print('OK: Restored variable symbols in 2.1')
    else:
        # Try without zero-width spaces
        vars_old_2 = '式中， 表示搜索空间， 表示目标函数， 表示约束集合'
        content, ok2 = do_replace(content, vars_old_2, vars_new)
        if ok2:
            total_replacements += 1
            print('OK: Restored variable symbols in 2.1 (alt match)')
        else:
            print('INFO: Could not restore variable symbols in 2.1')

    # ──────────────────────────────────────────────────────
    # ISSUE 3.3 (2.1): Supplement r_i^k definition
    # ──────────────────────────────────────────────────────
    r_old = '若候选解在各任务上的约束违反度和目标函数值已知，则其综合评价指标可表示为：'
    r_new = '若候选解 x_i 在任务 T_k 上的约束违反度和目标函数值已知，则其综合评价指标（标量适应度和技能因子）可分别表示为 r_i^k：'
    content, ok = do_replace(content, r_old, r_new)
    if ok:
        total_replacements += 1
        print('OK: Supplemented r_i^k definition')
    else:
        print('INFO: Could not supplement r_i^k definition')

    # ──────────────────────────────────────────────────────
    # ISSUE 3.4 (4.5.5): Add MPS ≥ 0 explanation
    # ──────────────────────────────────────────────────────
    mps_old = 'MPS 越小，说明算法在整个任务集上的平均相对表现越好。'
    mps_new = ('MPS(A) ≥ 0 恒成立，MPS=0 表示算法 A 在所有任务上均为最优；'
               'MPS 越小，说明算法在整个任务集上的平均相对表现越好。')
    content, ok = do_replace(content, mps_old, mps_new)
    if ok:
        total_replacements += 1
        print('OK: Added MPS ≥ 0 explanation')
    else:
        print('INFO: Could not add MPS direction explanation')

    # ──────────────────────────────────────────────────────
    # ISSUE 3.5 (4.4.2): Note ε_0 typical value in relative error
    # ──────────────────────────────────────────────────────
    # Look for relative error formula context
    eps_old = 'ε_0 为一个极小正常数'
    eps_new = 'ε_0 为一个极小正常数（本文取 ε_0 = 1.0，用以防止小尺度目标的相对误差过度膨胀）'
    content, ok = do_replace(content, eps_old, eps_new)
    if ok:
        total_replacements += 1
        print('OK: Added ε_0 value for relative error')
    else:
        print('INFO: Could not add ε_0 value for relative error')

    # ──────────────────────────────────────────────────────
    # ISSUE 2.5 (4.5.1): Clarify PIR denominator ε_0 = 1.0
    # ──────────────────────────────────────────────────────
    pir_eps_old = 'ε_0 是一个极小常数'
    pir_eps_new = 'ε_0 = 1.0 为分母下界，防止小尺度目标 PIR 过度膨胀'
    content, ok = do_replace(content, pir_eps_old, pir_eps_new)
    if ok:
        total_replacements += 1
        print('OK: Clarified PIR denominator constant')
    else:
        print('INFO: Could not clarify PIR denominator')

    # ──────────────────────────────────────────────────────
    # ISSUE 3.6 (3.3.2): Supplement state space extended feature binning table
    # ──────────────────────────────────────────────────────
    state_old = (
        '从配置层面看，CEC2006 主实验采用 progress_bins=6、feasibility_bins=5、improvement_bins=4、violation_bins=4，'
        '并启用 eq_ratio、scale、action_success、population_diversity、archive_improvement 和 tolerance_ratio 等扩展特征；'
        'CEC2020 RWCO 实验采用相近但略有差异的分箱设置。'
    )
    state_new = (
        '从配置层面看，CEC2006 主实验采用 progress_bins=6、feasibility_bins=5、improvement_bins=4、violation_bins=4，'
        '并启用 eq_ratio(bins=3)、scale(bins=2)、action_success(bins=2)、population_diversity(bins=2)、archive_improvement(bins=2) 和 tolerance_ratio(bins=2) 等扩展特征；'
        'CEC2020 RWCO 实验采用 progress_bins=5、feasibility_bins=4、improvement_bins=4、violation_bins=4 '
        '以及相同的扩展特征分箱配置。'
        '上述分箱配置使得 CEC2006 配置下状态空间约为 6×5×4×4×2⁵×3×2 = 30720 个离散状态。'
    )
    content, ok = do_replace(content, state_old, state_new)
    if ok:
        total_replacements += 1
        print('OK: Supplemented state space binning table')
    else:
        print('INFO: Could not supplement state space binning')

    # ──────────────────────────────────────────────────────
    # ISSUE 4.4 (3.3.3): stable_refine repair_sigma configuration
    # ──────────────────────────────────────────────────────
    stable_old = 'stable_refine 动作则面向后期高可行率场景，采用较小 F、较低扰动尺度和较弱修复强度'
    stable_new = 'stable_refine 动作则面向后期高可行率场景，采用较小 F、较低扰动尺度和较弱修复强度（repair_sigma=0.004）'
    content, ok = do_replace(content, stable_old, stable_new)
    if ok:
        total_replacements += 1
        print('OK: Clarified stable_refine repair_sigma')
    else:
        print('INFO: Could not clarify stable_refine repair_sigma')

    # ──────────────────────────────────────────────────────
    # ISSUE 5.1.2 (3.6): Supplement RL controller storage overhead
    # ──────────────────────────────────────────────────────
    complexity_old = (
        '总体复杂度可概括为'
    )
    complexity_new = (
        '总体复杂度可概括为'
        'RL 控制器的额外存储开销主要来自共享 Q 表，'
        '其大小约为各分箱数之积（CEC2006 配置下约 30720 个状态）。'
    )
    content, ok = do_replace(content, complexity_old, complexity_new)
    if ok:
        total_replacements += 1
        print('OK: Supplemented RL controller storage complexity')
    else:
        print('INFO: Could not supplement storage complexity')

    # ──────────────────────────────────────────────────────
    # ISSUE 5.1.3 (3.4): Enhance negative transfer protection section
    # ──────────────────────────────────────────────────────
    # Add description after the mention of negative_transfer_guard
    ntg_old = (
        '具体实现中，长期未解决、可行率较低、归一化违约较高或近期奖励为负的任务会获得更高采样权重'
    )
    ntg_new = (
        '具体实现中，长期未解决、可行率较低、归一化违约较高或近期奖励为负的任务会获得更高采样权重'
        '；此外，负迁移保护机制（negative_transfer_guard）包含多个子开关，'
        '可在检测到部署期负迁移时自动回退到安全动作，'
        '是一个可配置的完整子系统（包含启用开关、近邻估计容差、自动回退等）。'
    )
    content, ok = do_replace(content, ntg_old, ntg_new)
    if ok:
        total_replacements += 1
        print('OK: Enhanced negative transfer protection section')
    else:
        print('INFO: Could not enhance negative transfer protection')

    # ──────────────────────────────────────────────────────
    # ISSUE 5.2.1 (4.1.1): Supplement g10/g16 exclusion reasons
    # ──────────────────────────────────────────────────────
    g10_old = 'CEC2006 基准测试包含'
    g10_new = 'CEC2006 基准测试包含 24 个约束连续优化问题，本文排除了 g10 和 g16（因其维度较高且可行域极小，导致固定参数基线在有限评价次数下难以稳定进入可行域），实际使用 22 个任务。'
    content, ok = do_replace(content, g10_old, g10_new)
    if ok:
        total_replacements += 1
        print('OK: Supplemented g10/g16 exclusion reasons')
    else:
        print('INFO: Could not supplement g10/g16 exclusion')

    # ──────────────────────────────────────────────────────
    # ISSUE 5.2.2 (4.1.1): Supplement CEC2020 task selection
    # ──────────────────────────────────────────────────────
    rwco_old = 'CEC2020 RWCO 基准测试包含'
    rwco_new = 'CEC2020 RWCO 基准测试包含 19 个真实世界约束优化问题，本文共享配置使用 17 个任务（排除了 rwco05 等可行域难度过高任务），拆分配置使用 18 个任务。'
    content, ok = do_replace(content, rwco_old, rwco_new)
    if ok:
        total_replacements += 1
        print('OK: Supplemented CEC2020 task selection criteria')
    else:
        print('INFO: Could not supplement CEC2020 task selection')

    # ──────────────────────────────────────────────────────
    # ISSUE 5.3.3 (4.6.2): Clarify tie criterion for paired test
    # ──────────────────────────────────────────────────────
    tie_old = (
        '设 RL-CDE 在任务 ​ 上的获胜次数、失利次数和持平次数分别为'
    )
    tie_new = (
        '设 RL-CDE 在任务 ​ 上的获胜次数、失利次数和持平次数分别为'
        '（其中“持平”以绝对容差 1e-8 和相对容差 1e-6 为判定标准）'
    )
    content, ok = do_replace(content, tie_old, tie_new)
    if ok:
        total_replacements += 1
        print('OK: Clarified tie criterion for paired test')
    else:
        print('INFO: Could not clarify tie criterion')

    # ──────────────────────────────────────────────────────
    # ISSUE 1.4 (4.5.5): Update MPS formula description
    # ──────────────────────────────────────────────────────
    # Change from "比较算法集合 A" to pairwise description
    mps_formula_old = (
        '设比较算法集合为 ​，任务 ​ 上最优平均评分为'
    )
    mps_formula_new = (
        '当前实验仅在 CDE 与 RL-CDE 两者之间成对比较，设任务 ​ 上两算法评分中的最优值为'
    )
    content, ok = do_replace(content, mps_formula_old, mps_formula_new)
    if ok:
        total_replacements += 1
        print('OK: Updated MPS formula description')
    else:
        print('INFO: Could not update MPS formula description')

    # Also fix the MPS algorithm definition
    mps_algo_old = '则算法 ​ 的综合得分定义为'
    mps_algo_new = '则 MPS gain 为 CDE 与 RL-CDE 的 MPS 差值：MPS_gain = MPS_CDE - MPS_RL'
    content, ok = do_replace(content, mps_algo_old, mps_algo_new)
    if ok:
        total_replacements += 1
        print('OK: Updated MPS algorithm definition')
    else:
        print('INFO: Could not update MPS algorithm definition')

    # ──────────────────────────────────────────────────────
    # ISSUE 1.3 (4.5.4): Update RTS formula description
    # ──────────────────────────────────────────────────────
    # The current text describes RTS = TE * (STR - NTR)
    # Need to update to match code: RTS is composite score
    rts_formula_old = (
        '其中  与 分别对应正向迁移任务比例与负向迁移任务比例， 为所有正迁移任务上的平均性能提升率。'
        '该指标可以理解为“以正迁移强度为单位的净迁移广度”'
    )
    rts_formula_new = (
        '其中 STR 与 NTR 分别对应正向迁移任务比例与负向迁移任务比例。'
        'RTS 在代码实现中为复合评分：RTS = avg_PIR + min(0, worst_PIR) - 100×NTR + 10×mean_rank_biserial + 5×sig_better - 10×sig_worse，'
        '融合了平均 PIR、最差 PIR 惩罚、NTR 惩罚、rank-biserial 效应量奖励和显著性计数。'
        '论文中的 RTS = TE×(STR - NTR) 为简化表示，便于直观理解其物理含义。'
        '该指标可以理解为“以正迁移强度为单位的净迁移广度”'
    )
    content, ok = do_replace(content, rts_formula_old, rts_formula_new)
    if ok:
        total_replacements += 1
        print('OK: Updated RTS formula description')
    else:
        print('INFO: Could not update RTS formula description')

    # ──────────────────────────────────────────────────────
    # Summary
    # ──────────────────────────────────────────────────────
    print(f'\n========== SUMMARY ==========')
    print(f'Total successful replacements: {total_replacements}')

    # Check if content was modified
    if content == original_content:
        print('WARNING: No changes were made to the document!')
    else:
        print(f'Document modified (size change: {len(content) - len(original_content)} bytes)')

    # Step 4: Write modified document.xml back
    with open(doc_path, 'w', encoding='utf-8') as f:
        f.write(content)

    # Step 5: Repack to docx
    # Remove old file and recreate
    if os.path.exists(dst):
        os.remove(dst)
    with zipfile.ZipFile(dst, 'w', zipfile.ZIP_DEFLATED) as zout:
        for root, dirs, files in os.walk(unpack_dir):
            for file in files:
                full_path = os.path.join(root, file)
                arcname = os.path.relpath(full_path, unpack_dir)
                # Use forward slashes for ZIP compatibility
                arcname = arcname.replace('\\', '/')
                zout.write(full_path, arcname)
    print(f'Repacked to {dst}')

    # Step 6: Cleanup
    if os.path.exists(unpack_dir):
        shutil.rmtree(unpack_dir)
    print('Cleaned up temp files')

if __name__ == '__main__':
    main()
