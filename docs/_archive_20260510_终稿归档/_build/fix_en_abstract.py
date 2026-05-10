# -*- coding: utf-8 -*-
"""
Fix English abstract.
"""
import re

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

def main():
    with open('docs/_tmp_unpack/word/document.xml', 'r', encoding='utf-8') as f:
        content = f.read()

    old = (
        'Classical multifactorial evolutionary methods mainly rely on unified populations, '
        'unified representations, and cross-task mating to realize implicit individual-level transfer, '
        'but they still face large feasibility-region differences, severe negative transfer, '
        'and insufficient adaptability of fixed parameter settings in complex constrained scenarios. '
        'To address these issues, this study investigates a reinforcement learning enhanced '
        'constrained multitask optimization framework, namely RL-CDE, based on the current project implementation.'
    )
    new = (
        'Constrained optimization problems widely exist in engineering design, where solution efficiency '
        'heavily depends on parameter scheduling strategies. Fixed parameter strategies struggle to '
        'dynamically switch between exploration, constraint repair, and refinement stages, leading to '
        'insufficient adaptability in complex constrained scenarios. To address this issue, this study '
        'investigates RL-CDE, a reinforcement learning driven parameter control method for constrained '
        'differential evolution.'
    )

    # Find the paragraph
    for m in re.finditer(r'<w:p[ >].*?</w:p>', content, re.DOTALL):
        para = m.group()
        para_text = extract_para_text(para)
        if 'Classical multifactorial' in para_text:
            new_para, ok = replace_in_para(para, old, new)
            if ok:
                content = content[:m.start()] + new_para + content[m.end():]
                print('OK: English abstract')
            else:
                print('FAILED: English abstract')
            break

    with open('docs/_tmp_unpack/word/document.xml', 'w', encoding='utf-8') as f:
        f.write(content)

if __name__ == '__main__':
    main()
