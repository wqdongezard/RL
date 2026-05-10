# -*- coding: utf-8 -*-
"""
Fix references - delete MFEA-related references [1], [2], [8].
"""
import re

def extract_para_text(para_xml):
    return ''.join(re.findall(r'<w:t[^>]*>(.*?)</w:t>', para_xml))

def delete_para_content(para_xml):
    """Replace all w:t content with empty, preserving paragraph structure."""
    result = para_xml
    for m in reversed(list(re.finditer(r'<w:t([^>]*)>(.*?)</w:t>', result))):
        attrs = m.group(1)
        new_tag = '<w:t' + attrs + '></w:t>'
        result = result[:m.start()] + new_tag + result[m.end():]
    return result

def main():
    with open('docs/_tmp_unpack/word/document.xml', 'r', encoding='utf-8') as f:
        content = f.read()

    # Find and delete reference paragraphs
    ref_patterns = [
        '[1] Ong Y S, Gupta A. Evolutionary multitasking',
        '[2] Gupta A, Ong Y S, Feng L. Multifactorial evolution',
        '[8] Bali K K, Ong Y S, Gupta A, et al. Multifactorial evolutionary algorithm',
    ]

    total = 0
    for pattern in ref_patterns:
        for m in re.finditer(r'<w:p[ >].*?</w:p>', content, re.DOTALL):
            para = m.group()
            para_text = extract_para_text(para)
            if pattern in para_text:
                new_para = delete_para_content(para)
                content = content[:m.start()] + new_para + content[m.end():]
                print(f'Deleted: {pattern[:50]}...')
                total += 1
                break

    # Verify
    remaining = []
    for term in ['Gupta', 'multifactorial', 'MFEA']:
        count = content.count(term)
        if count > 0:
            remaining.append(f'{term}: {count}')
    if remaining:
        print(f'\nRemaining: {remaining}')
    else:
        print('\nAll MFEA references cleared!')

    print(f'\nTotal: {total}')

    with open('docs/_tmp_unpack/word/document.xml', 'w', encoding='utf-8') as f:
        f.write(content)

if __name__ == '__main__':
    main()
