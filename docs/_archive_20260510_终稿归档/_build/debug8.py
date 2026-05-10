# -*- coding: utf-8 -*-
import re

with open('docs/_tmp_unpack/word/document.xml', 'r', encoding='utf-8') as f:
    content = f.read()

# Find ALL paragraphs with problematic terms
problematic = ['多因子', '统一编码', '统一种群', '技能因子']
results = []
for m in re.finditer(r'<w:p[ >].*?</w:p>', content, re.DOTALL):
    para = m.group()
    para_text = ''.join(re.findall(r'<w:t[^>]*>(.*?)</w:t>', para))
    found = [t for t in problematic if t in para_text]
    if found:
        results.append(f'Terms: {found}')
        results.append(f'Pos: {m.start()}')
        results.append(f'Text: {repr(para_text)}')
        results.append('---')

with open('docs/_tmp_unpack/debug8.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(results))
