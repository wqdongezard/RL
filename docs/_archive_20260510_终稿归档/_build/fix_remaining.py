# -*- coding: utf-8 -*-
"""
Fix remaining MFEA remnants in document.xml.
"""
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
    with open('docs/_tmp_unpack/word/document.xml', 'r', encoding='utf-8') as f:
        content = f.read()

    # Build search strings with proper Unicode quotes
    p23_old = (
        '多任务约束优化的目标是在多个相关任务之间共享知识，以降低重复搜索成本并提升整体求解效率。'
        '经典多因子进化算法主要依赖统一种群、统一编码和跨任务交配实现个体级隐式迁移，'
        '但在复杂约束场景下仍容易受到可行域差异大、负迁移明显和固定参数适应性不足等因素的影响。'
        '针对上述问题，本文结合当前项目实现，围绕强化学习增强的多任务约束进化优化框架 RL-CDE 展开研究。'
        '该框架以 CDE 为搜索内核，以 Q-learning 为参数控制器，将进化参数调度建模为强化学习中的序列决策问题，'
        '并通过跨任务共享控制策略实现参数经验的策略级迁移。'
    )
    p23_new = (
        '约束优化问题广泛存在于工程设计中，其求解效率高度依赖搜索算法的参数调度策略。'
        '固定参数策略难以在探索、约束修复与精修阶段之间动态切换，导致复杂约束场景下适应性不足。'
        '针对上述问题，本文围绕强化学习驱动的约束差分进化参数控制方法 RL-CDE 展开研究。'
        '该方法以约束差分进化（CDE）为搜索内核，以 Q-learning 为参数控制器，'
        '将进化参数调度建模为序列决策问题，并通过跨任务共享控制策略实现参数经验的策略级复用。'
    )

    p56_old = (
        '从发展脉络上看，进化多任务优化在近十年间逐步形成了较完整的研究体系。'
        'Ong 和 Gupta 从认知多任务角度讨论了进化算法处理多任务问题的理论基础与应用意义；'
        'Gupta 等提出 CDE，系统建立了统一种群下的多任务进化框架；'
        'Bali 等在 CDE-II 中引入在线迁移参数估计，以降低人工设定迁移强度带来的不确定性；'
        'Feng 等进一步提出显式自编码迁移机制，以增强异构任务间的表示共享能力。'
        '综合近期综述可见，当前研究热点已从早期的统一编码与交叉迁移，'
        '扩展到自适应迁移、显式知识映射、任务相关性建模以及可解释性分析等方向。'
    )
    p56_new = (
        '从发展脉络上看，差分进化自 Storn 和 Price 提出以来，已发展出丰富的变体与改进。'
        '在约束处理方面，可行优先规则、ε 约束松弛和约束修复算子是三类主要机制。'
        '在参数控制方面，jDE、SaDE、JADE、SHADE 等方法通过自适应机制动态调整缩放因子 F 和交叉概率 CR；'
        'Eiben 等将参数控制分为确定性、适应性和自适应三类，'
        'Karafotias 等的综述进一步总结了参数控制的发展趋势。'
        '在强化学习与进化算法结合方面，RL 已被用于算子选择、参数控制和局部搜索调度等任务。'
        '上述工作为本文使用 Q-learning 进行 CDE 参数控制提供了方法基础。'
    )

    # Section 2.1 remaining paragraphs
    # P83 - the "设统一搜索空间为" paragraph
    p83_old = '约束差分进化（CDE）在标准差分进化框架中引入约束处理机制，用于求解带不等式和等式约束的连续优化问题。设搜索空间为 ​，统一种群为'
    p83_new = '约束差分进化（CDE）在标准差分进化框架中引入约束处理机制，用于求解带不等式和等式约束的连续优化问题。设搜索空间为'

    # P92 - the skill factor paragraph
    p92_old = '若候选解 ​ 在任务 ​ 上的排序为 ​，则其标量适应度和技能因子可分别表示为：'
    p92_new = '若候选解在各任务上的约束违反度和目标函数值已知，则其综合评价指标可表示为：'

    replacements = [
        (p23_old, p23_new, 'P23 Chinese Abstract'),
        (p56_old, p56_new, 'P56 Gupta/Bali'),
        (p83_old, p83_new, 'P83 Section 2.1'),
        (p92_old, p92_new, 'P92 Skill Factor'),
    ]

    total = 0
    for old, new, name in replacements:
        content, ok = do_replace(content, old, new)
        if ok:
            print(f'OK: {name}')
            total += 1
        else:
            print(f'NOT FOUND: {name}')

    # Fix reference [8] - restore correct title if it was changed
    content, ok = do_replace(content,
        'Multifactorial evolutionary algorithm with online transfer parameter estimation: CDE-II',
        'Multifactorial evolutionary algorithm with online transfer parameter estimation: MFEA-II')
    if ok:
        print('Fixed reference [8]')
        total += 1

    # Check remaining
    remaining = []
    for term in ['多因子', '统一编码', '统一种群', '技能因子', '经典统一种群式']:
        count = content.count(term)
        if count > 0:
            remaining.append(f'{term}: {count}')
    if remaining:
        print(f'\nRemaining: {remaining}')
    else:
        print('\nAll problematic terms cleared!')

    print(f'\nTotal: {total}')

    with open('docs/_tmp_unpack/word/document.xml', 'w', encoding='utf-8') as f:
        f.write(content)

if __name__ == '__main__':
    main()
