# 문서 RAG 의 다섯 단계 — docs/rag_rules.md 의 규칙을 그대로 따른다.
# 문서 읽기 → 청크 나누기 → 색인 만들기 → 검색 → 프롬프트 만들기
import os
import unicodedata

import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer


# 1단계 — 문서 읽기
def load_pdfs(folder):
    """폴더의 PDF 를 파일 이름 순서로 읽어, 쪽마다 {'file', 'page', 'text'} 목록을 돌려준다."""
    names = [n for n in os.listdir(folder) if n.lower().endswith('.pdf')]
    items = sorted((unicodedata.normalize('NFC', n), n) for n in names)
    pages = []
    for nfc_name, real_name in items:
        reader = PdfReader(os.path.join(folder, real_name))
        for i, page in enumerate(reader.pages, start=1):
            text = ' '.join((page.extract_text() or '').split())
            pages.append({'file': nfc_name, 'page': i, 'text': text})
    return pages


def load_pdf_bytes(name, data):
    """옆 메뉴에서 올린 PDF(바이트)를 load_pdfs 와 같은 규칙으로 쪽마다 읽는다."""
    import io
    reader = PdfReader(io.BytesIO(data))
    name = unicodedata.normalize('NFC', name)
    return [{'file': name, 'page': i, 'text': ' '.join((p.extract_text() or '').split())}
            for i, p in enumerate(reader.pages, start=1)]


# 2단계 — 청크 나누기
def make_chunks(pages, size=300, overlap=50):
    """쪽마다 글을 size 글자씩, overlap 글자 겹치게 자른다(쪽을 넘지 않는다)."""
    step = size - overlap
    chunks = []
    for p in pages:
        text, base = p['text'], p['file'][:-4] if p['file'].lower().endswith('.pdf') else p['file']
        start, n = 0, 0
        while start < len(text):
            n += 1
            chunks.append({'id': f"{base}-p{p['page']}-{n}", 'file': p['file'],
                           'page': p['page'], 'text': text[start:start + size]})
            if start + size >= len(text):
                break
            start += step
    return chunks


# 3단계 — 색인 만들기
def build_index(chunks):
    """청크 글로 글자 2개 단위 TF-IDF 색인을 만든다."""
    vectorizer = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 2))
    matrix = vectorizer.fit_transform([c['text'] for c in chunks])
    return {'vectorizer': vectorizer, 'matrix': matrix, 'chunks': chunks}


# 4단계 — 검색
def search(index, question, k=3):
    """질문과 코사인 유사도가 가장 큰 청크 k개를 [{'chunk', 'score'}] 로 돌려준다."""
    q = index['vectorizer'].transform([question])
    scores = (index['matrix'] @ q.T).toarray().ravel()
    scores = np.round(scores, 4)
    order = np.argsort(-scores, kind='stable')[:k]
    return [{'chunk': index['chunks'][i], 'score': float(scores[i])} for i in order]


# 5단계 — 프롬프트 만들기
def build_prompt(question, results):
    """찾은 청크와 질문, 규칙을 묶어 챗 AI 에 넣을 RAG 프롬프트를 만든다."""
    lines = [
        '[시스템] 너는 포켓몬 정보 도우미다.',
        '아래 <자료>에 있는 내용만 근거로 답하라.',
        '자료에 답이 없으면 "제공된 자료에서 찾을 수 없습니다"라고 말하라.',
        '각 문장 끝에 근거 자료 번호를 [1]처럼 붙여라.',
        '',
        '<자료>',
    ]
    for i, r in enumerate(results, start=1):
        c = r['chunk']
        lines.append(f"[{i}] ({c['file']} p.{c['page']}) {c['text']}")
    lines += ['</자료>', '', f'[질문] {question}']
    return '\n'.join(lines)
