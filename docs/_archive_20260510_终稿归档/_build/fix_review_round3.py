# -*- coding: utf-8 -*-
"""
Final fix round for remaining issues.
"""
import re
import os
import shutil
import zipfile

LQ = '“'  # Left double quote "
RQ = '”'  # Right double quote "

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

    # ── RTS formula fix (4.5.4) ──
    # The paragraph ends with "...（Robust Transfer Score, RTS）为"
    # The formula is in OMML. Append note about simplified vs actual formula.
    rts_old = 'RTS）为'
    rts_new = (
        'RTS）为'
        'RTS = TE·(STR - NTR)（简化形式；代码实现中 RTS 融合了平均PIR、最差PIR惩罚、NTR惩罚、rank-biserial效应量和显著性计数六项指标）。'
        '该指标可理解'
    )
    content, ok = do_replace(content, rts_old, rts_new)
    if ok:
        total += 1
        print('OK: Updated RTS formula description')
    else:
        print('INFO: Could not update RTS formula (pos 2)')

    # ── g10/g16 exclusion (4.1.1) ──
    cec2006_old = (
        '本文将 CEC2006 约束连续优化测试集与 CEC2020 RWCO 真实世界约束优化问题共同作为 RL-CDE 的核心评测基准。'
        'CEC2006 提供了覆盖线性与非线性约束、不等式约束与等式约束、不同维度和不同可行域比例的经典测试问题'
    )
    cec2006_new = (
        '本文将 CEC2006 约束连续优化测试集（24 个问题，本文排除 g10 和 g16 因其维度过高且可行域极小导致基线在有限评价下难以稳定进入可行域，实际使用 22 个）'
        '与 CEC2020 RWCO 真实世界约束优化问题（19 个任务，本文共享配置排除 rwco05 等可行域难度过高任务后使用 17 个，拆分配置使用 18 个）共同作为 RL-CDE 的核心评测基准。'
        'CEC2006 提供了覆盖线性与非线性约束、不等式约束与等式约束、不同维度和不同可行域比例的经典测试问题'
    )
    content, ok = do_replace(content, cec2006_old, cec2006_new)
    if ok:
        total += 1
        print('OK: Supplemented g10/g16 exclusion and CEC2020 task selection')
    else:
        print('INFO: Could not supplement CEC2006/CEC2020 task selection')

    print(f'\nRound 3 replacements: {total}')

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
