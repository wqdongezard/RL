# -*- coding: utf-8 -*-
"""
Fix MFEA remnants in document.xml.
Uses “ and ” for Chinese quotes to match document encoding.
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
    with open('docs/_tmp_unpack/word/document.xml', 'r', encoding='utf-8') as f:
        content = f.read()

    replacements = [
        # P49 Literature Review - note the [2] at the end
        (
            f'在该研究脉络中，多因子进化算法及其扩展模型构成了进化多任务优化的代表性方法。CDE 通过统一编码、统一种群、技能因子和跨任务交配等机制，实现多个任务之间的隐式知识迁移；CDE-II 进一步通过在线估计迁移参数来缓解任务相关性未知所导致的迁移风险；显式自编码迁移方法则尝试通过学习跨任务表示映射增强知识传递的有效性。上述工作共同说明，多任务优化研究已从{LQ}能否迁移{RQ}逐步转向{LQ}迁移什么、何时迁移以及如何控制迁移{RQ}。',
            '在进化计算的参数控制研究脉络中，差分进化（Differential Evolution, DE）因其参数敏感性高、搜索行为阶段性明显，成为参数自适应控制的重要研究对象。约束差分进化（CDE）在 DE 基础上引入约束处理机制，其参数调度策略直接影响可行域的发现速度和最终解质量。Eiben 等将进化算法的参数控制方法分为确定性控制、适应性控制和自适应控制三类；近年来的研究表明，将参数控制建模为序列决策问题并用强化学习进行调度，能够在复杂约束场景下实现更灵活的阶段感知参数切换。'
        ),

        # P52 Relationship Positioning
        (
            f'基于此，本文围绕当前项目中的 RL-CDE 框架展开研究。该框架并非严格意义上的经典统一种群式 CDE，而是采用{LQ}CDE 搜索内核 + 跨任务共享强化学习控制器{RQ}的设计思路，将知识迁移的载体由个体级隐式迁移转化为策略级显式迁移。该研究既贴合现有项目实现，也为多任务约束优化中{LQ}策略级迁移、约束感知控制与稳定部署{RQ}三者的结合提供了新的研究视角。',
            f'基于此，本文围绕 RL-CDE 方法展开研究。该方法采用{LQ}CDE 搜索内核 + 跨任务共享强化学习控制器{RQ}的设计思路：底层是一个固定结构但参数可变的约束差分进化求解器，上层是在多任务上联合训练的 Q-learning 参数控制器。与传统的单任务固定参数调度不同，RL-CDE 将参数控制经验作为跨任务共享的对象——知识复用的载体从候选解层面转移到了参数控制策略层面。'
        ),

        # P74 Innovation point
        (
            '本文将跨任务知识共享从候选解层面提升到参数控制策略层面，降低了对统一编码和任务维度一致性的依赖。',
            '本文将跨任务知识共享从候选解层面提升到参数控制策略层面，避免了传统方法对任务编码一致性的强依赖。'
        ),

        # P83 Section 2.1 - MFEA definition
        (
            '在现有研究中，多因子进化算法（Multifactorial Evolutionary Algorithm, CDE）是进化多任务优化的代表性模型。设统一搜索空间为',
            '约束差分进化（CDE）在标准差分进化框架中引入约束处理机制，用于求解带不等式和等式约束的连续优化问题。设搜索空间为'
        ),

        # P92 - skill factor
        (
            '若个体',
            '若候选解'
        ),

        # P95 - MFEA mechanism summary
        (
            '该机制通过统一编码、技能因子和跨任务交配实现个体层面的隐式知识迁移。CDE 及其后续扩展方法表明，多任务求解的有效性并不完全依赖于任务目标的一致，而更取决于迁移载体是否能够准确表征可复用的搜索信息。随着研究的深入，迁移控制、任务相关性建模和显式知识表达逐渐成为 EMTO 的重要发展方向。',
            '上述参数控制方法为约束差分进化中的参数调度提供了理论基础。研究表明，参数调度策略的有效性取决于其能否根据搜索状态动态切换探索与开发的平衡。随着研究的深入，基于状态反馈的自适应参数控制逐渐成为进化计算领域的重要发展方向。'
        ),

        # P146 Migration description
        (
            f'本文提出的算法是一种{LQ}CDE 搜索内核 + 跨任务共享强化学习控制器{RQ}的 RL-CDE 框架。经典 CDE 的迁移主要发生在个体编码和跨任务交配层面，而本文的迁移载体是跨任务共享的参数控制经验。其总体思想可概括为',
            f'本文提出的 RL-CDE 方法由两个层次组成：底层是固定结构但参数可变的约束差分进化求解器（CDE），上层是在多任务上联合训练的 Q-learning 参数控制器。传统进化多任务优化中的知识迁移主要发生在候选解层面，而本文的迁移载体是跨任务共享的参数控制经验。其总体思想可概括为'
        ),

        # P148 MFEA concepts
        (
            f'这种设计既保留了多任务共享知识的核心思想，又降低了统一编码和显式跨任务交配对任务同构性的依赖。',
            f'这种设计既保留了多任务共享知识的核心思想，又避免了传统方法对任务编码一致性和种群结构统一性的强依赖。'
        ),

        # P310 MFEA concepts
        (
            f'需要进一步强调的是，多任务共享发生在控制器层面而非种群层面。不同任务在任一时刻仍维持各自独立的种群、评价函数和约束结构，但它们在训练阶段共同更新同一张 Q 表，因此跨任务迁移的对象是{LQ}状态到动作的控制经验{RQ}，而不是候选解本身。该机制既保留了多任务共享知识的优势，又避免了强行统一编码所带来的额外限制。',
            f'需要进一步强调的是，跨任务共享发生在控制器层面而非种群层面。不同任务在任一时刻仍维持各自独立的种群、评价函数和约束结构，但它们在训练阶段共同更新同一张 Q 表，因此跨任务迁移的对象是{LQ}状态到动作的控制经验{RQ}，而不是候选解本身。该机制既保留了跨任务共享知识的优势，又避免了强制统一任务编码维度所带来的限制。'
        ),

        # P400 Unified population
        (
            '结构轻量，不依赖复杂的统一种群协同进化框架；',
            '结构轻量，不依赖复杂的跨任务种群协同进化框架；'
        ),

        # P406 Chapter summary
        (
            f'本章围绕 RL-CDE 的算法设计进行了系统阐述。从问题建模层面说明了本文方法与经典统一种群式 CDE 的联系与区别，明确本文属于一种策略级知识迁移框架。其次详细介绍了基线 CDE 搜索内核',
            f'本章围绕 RL-CDE 的算法设计进行了系统阐述。从问题建模层面说明了本文方法与现有参数控制方法的区别——本文将参数控制建模为序列决策问题，通过跨任务训练实现策略级知识复用。其次详细介绍了 CDE 搜索内核的组成'
        ),
    ]

    total = 0
    for old, new in replacements:
        content, ok = do_replace(content, old, new)
        if ok:
            total += 1
            # Get first 30 chars of old for display
            display = old[:30]
            print(f'OK: {display}...')
        else:
            display = old[:30]
            print(f'NOT FOUND: {display}...')

    # Fix reference [8] title
    ref8_old = 'Multifactorial evolutionary algorithm with online transfer parameter estimation: CDE-II'
    ref8_new = 'Multifactorial evolutionary algorithm with online transfer parameter estimation: MFEA-II'
    content, ok = do_replace(content, ref8_old, ref8_new)
    if ok:
        print('Fixed reference [8] title')
        total += 1

    # Handle section 2.1 remaining paragraphs
    # P92 - the paragraph about skill factor and scalar fitness
    # This paragraph needs to be completely rewritten
    # The text "若个体" was already replaced with "若候选解" but the rest still mentions 技能因子

    # P95 - already handled above

    # Check remaining problematic terms
    remaining = []
    for term in ['多因子', '统一编码', '统一种群', '技能因子', '经典统一种群式']:
        count = content.count(term)
        if count > 0:
            remaining.append(f'{term}: {count}')
    if remaining:
        print(f'\nRemaining: {remaining}')
    else:
        print('\nAll problematic terms cleared!')

    print(f'\nTotal replacements: {total}')

    with open('docs/_tmp_unpack/word/document.xml', 'w', encoding='utf-8') as f:
        f.write(content)

if __name__ == '__main__':
    main()
