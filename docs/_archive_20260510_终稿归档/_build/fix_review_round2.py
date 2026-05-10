# -*- coding: utf-8 -*-
"""
Second fix script for remaining issues that first script couldn't match.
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

def main():
    dst = 'docs/初稿_c.docx'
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

    # ── ISSUE 3.1 (3.5.5): Fix "动作" to "奖励 r_t" ──
    # Text: "动作 ​ 的好坏并不是由即时局部变化决定"
    old1 = '动作 ​ 的好坏并不是由即时局部变化决定'
    new1 = '奖励 r_t 的好坏并不是由即时局部变化决定'
    content, ok = do_replace(content, old1, new1)
    if ok:
        total += 1
        print('OK: Fixed 3.5.5 notation - changed 动作 to 奖励 r_t')
    else:
        print('INFO: Could not fix 3.5.5 notation')

    # ── ISSUE 1.3 (4.5.4): Update RTS formula description ──
    # The RTS definition paragraph starts with:
    # "成功迁移率 STR 和迁移效率 TE 分别从..."
    # Add clarification that formula is simplified
    rts_old = (
        '成功迁移率 STR 和迁移效率 TE 分别从'
        + LQ + '正迁移是否广泛' + RQ + '和'
        + LQ + '正迁移平均有多强' + RQ
        + '两个角度描述共享控制策略的效果，但二者均未显式计入负迁移带来的风险。'
        '若一种策略在大多数任务上表现良好，却在少数任务上引入极强退化，其整体实用性仍然存疑。为此，本文定义稳健迁移分数（Robust Transfer Score, RTS）为'
    )
    rts_new = (
        '成功迁移率 STR 和迁移效率 TE 分别从'
        + LQ + '正迁移是否广泛' + RQ + '和'
        + LQ + '正迁移平均有多强' + RQ
        + '两个角度描述共享控制策略的效果，但二者均未显式计入负迁移带来的风险。'
        '若一种策略在大多数任务上表现良好，却在少数任务上引入极强退化，其整体实用性仍然存疑。为此，本文定义稳健迁移分数（Robust Transfer Score, RTS），'
        '代码实现中采用复合评分 RTS = avg_PIR + min(0, worst_PIR) - 100×NTR + 10×mean_rank_biserial + 5×sig_better - 10×sig_worse，'
        '论文中为简化表达采用 RTS = TE · (STR - NTR)'
    )
    content, ok = do_replace(content, rts_old, rts_new)
    if ok:
        total += 1
        print('OK: Updated RTS formula description in 4.5.4')
    else:
        print('INFO: Could not update RTS formula')

    # ── ISSUE 2.5 (4.5.1): Clarify PIR denominator ──
    # The PIR definition text: "本文定义性能提升率（Performance Improvement Rate, PIR）为"
    # The formula is in OMML, but we can add a note after
    pir_old = (
        '为了直接度量 RL 控制器相对固定参数基线的任务级收益，本文定义性能提升率'
        '（Performance Improvement Rate, PIR）为'
    )
    pir_new = (
        '为了直接度量 RL 控制器相对固定参数基线的任务级收益，本文定义性能提升率'
        '（Performance Improvement Rate, PIR）为'
        '（其中分母下界 ε_0 = 1.0，用于防止小尺度目标的 PIR 过度膨胀）'
    )
    content, ok = do_replace(content, pir_old, pir_new)
    if ok:
        total += 1
        print('OK: Clarified PIR denominator constant')
    else:
        print('INFO: Could not clarify PIR denominator')

    # ── ISSUE 3.5 (4.4.2): Note ε_0 value for relative error ──
    re_old = '对存在公开参考最优值的测试任务，本文采用相对误差（Relative Error, RE）描述最终可行解与参考最优值之间的差距。设参考最优值为'
    re_new = '对存在公开参考最优值的测试任务，本文采用相对误差（Relative Error, RE）描述最终可行解与参考最优值之间的差距（分母下界 ε_0 = 1.0）。设参考最优值为'
    content, ok = do_replace(content, re_old, re_new)
    if ok:
        total += 1
        print('OK: Added ε_0 value for relative error in 4.4.2')
    else:
        print('INFO: Could not add ε_0 for relative error')

    # ── ISSUE 5.2.1 (4.1.1): Supplement g10/g16 exclusion ──
    # Find 4.1.1 body text
    g10_old = 'CEC2006 包含 24 个约束连续优化问题，其中'
    g10_new = 'CEC2006 包含 24 个约束连续优化问题，本文排除了 g10 和 g16（因维度较高且可行域极小，固定参数基线在有限评价次数下难以稳定进入可行域），实际使用 22 个任务，其中'
    content, ok = do_replace(content, g10_old, g10_new)
    if ok:
        total += 1
        print('OK: Supplemented g10/g16 exclusion reasons')
    else:
        # Try alternate text
        g10_alt = 'CEC2006 基准问题集包含'
        g10_alt_new = 'CEC2006 基准问题集包含 24 个约束连续优化问题，本文排除了 g10 和 g16（因维度较高且可行域极小，固定参数基线在有限评价次数下难以稳定进入可行域），实际使用 22 个任务。'
        content, ok2 = do_replace(content, g10_alt, g10_alt_new)
        if ok2:
            total += 1
            print('OK: Supplemented g10/g16 exclusion (alt match)')
        else:
            print('INFO: Could not find CEC2006 text for g10/g16 exclusion')

    # ── ISSUE 5.2.2 (4.1.1): Supplement CEC2020 task selection ──
    # Search for CEC2020 RWCO description in body
    rwco_old = 'CEC2020 RWCO 包含 19 个'
    rwco_new = 'CEC2020 RWCO 包含 19 个真实世界约束优化问题，本文共享配置采用 17 个任务（排除了 rwco05 等可行域难度过高任务），拆分配置采用 18 个任务。'
    content, ok = do_replace(content, rwco_old, rwco_new)
    if ok:
        total += 1
        print('OK: Supplemented CEC2020 task selection criteria')
    else:
        rwco_alt = 'CEC2020 RWCO 基准测试集包含'
        rwco_alt_new = 'CEC2020 RWCO 基准测试集包含 19 个真实世界约束优化问题，本文共享配置采用 17 个任务（排除了 rwco05 等可行域难度过高任务），拆分配置采用 18 个任务。'
        content, ok2 = do_replace(content, rwco_alt, rwco_alt_new)
        if ok2:
            total += 1
            print('OK: Supplemented CEC2020 task selection (alt match)')
        else:
            print('INFO: Could not find CEC2020 text')

    print(f'\nTotal replacements in round 2: {total}')

    # Write back
    with open(doc_path, 'w', encoding='utf-8') as f:
        f.write(content)

    # Repack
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
