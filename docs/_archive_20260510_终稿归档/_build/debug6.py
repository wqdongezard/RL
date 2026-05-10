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

with open('docs/_tmp_unpack/word/document.xml', 'r', encoding='utf-8') as f:
    content = f.read()

# Test P23 replacement
old = '多任务约束优化的目标是在多个相关任务之间共享知识，以降低重复搜索成本并提升整体求解效率。经典多因子进化算法主要依赖统一种群、统一编码和跨任务交配实现个体级隐式迁移，但在复杂约束场景下仍容易受到可行域差异大、负迁移明显和固定参数适应性不足等因素的影响。针对上述问题，本文结合当前项目实现，围绕强化学习增强的多任务约束进化优化框架 RL-CDE 展开研究。该框架以 CDE 为搜索内核，以 Q-learning 为参数控制器，将进化参数调度建模为强化学习中的序列决策问题，并通过跨任务共享控制策略实现参数经验的策略级迁移。'
new = '约束优化问题广泛存在于工程设计中，其求解效率高度依赖搜索算法的参数调度策略。固定参数策略难以在探索、约束修复与精修阶段之间动态切换，导致复杂约束场景下适应性不足。针对上述问题，本文围绕强化学习驱动的约束差分进化参数控制方法 RL-CDE 展开研究。该方法以约束差分进化（CDE）为搜索内核，以 Q-learning 为参数控制器，将进化参数调度建模为序列决策问题，并通过跨任务共享控制策略实现参数经验的策略级复用。'

with open('docs/_tmp_unpack/debug6.txt', 'w', encoding='utf-8') as f:
    # Find the paragraph
    for m in re.finditer(r'<w:p[ >].*?</w:p>', content, re.DOTALL):
        para = m.group()
        para_text = extract_para_text(para)
        if '多任务约束优化的目标' in para_text:
            f.write(f'Found para at {m.start()}\n')
            f.write(f'Old in para_text: {old in para_text}\n')

            # Try replacement
            new_para, ok = replace_in_para(para, old, new)
            f.write(f'Replace result: {ok}\n')
            if ok:
                new_text = extract_para_text(new_para)
                f.write(f'New text: {new_text[:100]}\n')

                # Test full content replacement
                new_content = content[:m.start()] + new_para + content[m.end():]
                # Verify the replacement worked
                if old not in new_content:
                    f.write('Old text removed from content: YES\n')
                else:
                    f.write('Old text removed from content: NO\n')
                if new in new_content:
                    f.write('New text in content: YES\n')
                else:
                    f.write('New text in content: NO\n')
            break
