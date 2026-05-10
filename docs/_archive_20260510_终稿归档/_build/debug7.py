# -*- coding: utf-8 -*-
import re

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

with open('docs/_tmp_unpack/word/document.xml', 'r', encoding='utf-8') as f:
    content = f.read()

# Test all replacements in order
replacements = [
    ('P49', '在该研究脉络中，多因子进化算法及其扩展模型'),
    ('P52', '基于此，本文围绕当前项目中的 RL-CDE'),
    ('P74', '本文将跨任务知识共享从候选解层面提升到参数控制策略层面'),
    ('P83', '在现有研究中，多因子进化算法（Multifactorial Evolutionary Algorithm'),
    ('P92', '若个体'),
    ('P95', '该机制通过统一编码、技能因子和跨任务交配'),
    ('P146', '本文提出的算法是一种'),
    ('P148', '这种设计既保留了多任务共享知识的核心思想'),
    ('P310', '需要进一步强调的是，多任务共享发生在控制器层面'),
    ('P400', '结构轻量，不依赖复杂的统一种群协同进化框架'),
    ('P406', '本章围绕 RL-CDE 的算法设计进行了系统阐述'),
]

with open('docs/_tmp_unpack/debug7.txt', 'w', encoding='utf-8') as f:
    for name, search in replacements:
        found = False
        for m in re.finditer(r'<w:p[ >].*?</w:p>', content, re.DOTALL):
            para = m.group()
            para_text = extract_para_text(para)
            if search in para_text:
                found = True
                f.write(f'{name}: FOUND at {m.start()}, text={para_text[:80]}\n')
                break
        if not found:
            f.write(f'{name}: NOT FOUND\n')
