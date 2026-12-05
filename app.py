# 포켓몬 문서 RAG — Streamlit 대시보드 (SPEC.md 1 ~ 6단계)
# app.py 는 rag.py · analysis.py 의 함수 결과만 보여 준다. AI 를 직접 호출하지 않는다.
import os
import sys
import types

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'tests'))

import analysis as A  # noqa: E402
from check import run_cases  # noqa: E402

try:
    import rag as R
except Exception:  # rag.py 가 없거나 오류가 있어도 대시보드는 멈추지 않는다
    R = types.ModuleType('rag')

TEAM = '11조'  # 화면 맨 아래에 보이는 조 번호 (학번 · 이름은 넣지 않는다)


def _find_pdf_dir():
    """docs/pdf 를 먼저 보고, 없으면 PDF 가 들어 있는 다른 폴더(docs, 저장소 맨 위 등)를 찾는다."""
    first = [os.path.join(ROOT, 'docs', 'pdf'), os.path.join(ROOT, 'docs'), ROOT]
    for d in first:
        if os.path.isdir(d) and any(n.lower().endswith('.pdf') for n in os.listdir(d)):
            return d
    for d, _, files in os.walk(ROOT):
        if 'extra' not in d and any(n.lower().endswith('.pdf') for n in files):
            return d
    return first[0]


PDF_DIR = _find_pdf_dir()
CSV_PATH = os.path.join(ROOT, 'data', 'pokemon.csv')
SIX = ['HP', '공격', '방어', '특수공격', '특수방어', '스피드']

st.set_page_config(page_title='포켓몬 문서 RAG', layout='wide')
st.title('포켓몬 문서 RAG')


# ---------- 자료 읽기 ----------
@st.cache_data
def base_pages():
    return R.load_pdfs(PDF_DIR)


@st.cache_data
def pages_from_upload(name, data):
    return R.load_pdf_bytes(name, data)


@st.cache_resource
def index_for(key, _chunks):
    return R.build_index(_chunks)


@st.cache_data
def data():
    return A.load_data(CSV_PATH)


df = data()

# 옆 메뉴 — PDF 올리기
st.sidebar.header('PDF 올리기')
uploads = st.sidebar.file_uploader('검색 대상에 더할 PDF', type=['pdf'], accept_multiple_files=True)

if not os.path.isdir(PDF_DIR) or not any(n.lower().endswith('.pdf') for n in os.listdir(PDF_DIR)):
    st.error('PDF 를 찾지 못했습니다. GitHub 저장소의 docs/pdf 폴더에 PDF 4개를 올린 뒤 앱을 다시 시작하세요.')
    st.stop()
pages = list(base_pages())
for f in uploads or []:
    pages += pages_from_upload(f.name, f.getvalue())
chunks = R.make_chunks(pages)
index_key = tuple((f.name, f.size) for f in (uploads or []))
index = index_for(index_key, chunks)
n_files = len({p['file'] for p in pages})
st.sidebar.markdown(f'**검색 대상: PDF {n_files}개 · {len(pages)}쪽 · 청크 {len(chunks)}개**')


# ---------- ③ 정답 확인에 쓰는 도우미 ----------
def find_stat(q):
    for s in ['특수공격', '특수방어']:
        if s in q:
            return s
    hits = []
    for s in ['HP', '공격', '방어', '스피드', '총합']:
        if s in q:
            hits.append((q.index(s), s))
    for w, s in [('빠르', '스피드'), ('빨라', '스피드'), ('속도', '스피드'), ('체력', 'HP')]:
        if w in q:
            hits.append((q.index(w), s))
    return min(hits)[1] if hits else '총합'


def find_type(q):
    hits = []
    for t in A.TYPES:
        key = t + '타입' if t in ['물', '풀', '독', '땅', '악'] else t
        alt = t + ' 타입'
        pos = [p for p in (q.find(key), q.find(alt) if key == t + '타입' else -1) if p >= 0]
        if pos:
            hits.append((min(pos), t))
    return min(hits)[1] if hits else None


def radar(values_by_name, key):
    fig = go.Figure()
    for name, vals in values_by_name.items():
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=SIX + SIX[:1], fill='toself', name=name))
    fig.update_layout(height=340, margin=dict(l=30, r=30, t=30, b=30), polar=dict(radialaxis=dict(visible=True, tickfont=dict(size=9), angle=90)))
    st.plotly_chart(fig, use_container_width=True, key=key)


def has_type(t):
    return df[(df['타입1'] == t) | (df['타입2'] == t)]


def answer_check(q):
    stat = find_stat(q)
    names = A.find_pokemon(df, q)
    if names:
        name = names[0]
        row = df[df['이름'] == name].iloc[0]
        rk = A.stat_rank(df, name, stat)
        st.markdown(f'**{name}** — {stat} **{int(row[stat])}** · {rk["순위"]}위 · 상위 {rk["상위%"]}%')
        st.caption(f'전체 {len(df)}종 기준 · 구분: {row["구분"]}')
        radar({name: [int(row[s]) for s in SIX]}, key=f'radar_poke_{name}')
        return
    t = find_type(q)
    if t:
        cnt = int(A.type_counts(df)[t])
        tmean = float(A.type_stat_mean(df, stat)[t])
        allmean = A.stat_stats(df, stat)['평균']
        c1, c2, c3 = st.columns(3)
        c1.metric(f'{t} 타입 포켓몬 수', f'{cnt}종')
        c2.metric(f'{t} {stat} 평균', f'{tmean}')
        c3.metric(f'전체 {stat} 평균', f'{allmean}')
        radar({f'{t} 평균': [float(A.type_stat_mean(df, s)[t]) for s in SIX],
               '전체 평균': [A.stat_stats(df, s)['평균'] for s in SIX]}, key=f'radar_type_{t}')
        top = has_type(t).sort_values(stat, ascending=False, kind='stable').head(5)
        st.markdown(f'**{t} 타입 {stat} 상위 5**')
        st.dataframe(top[['이름', '구분', stat]].rename(columns={stat: '값'}), hide_index=True,
                     use_container_width=True)
        return
    st.info('질문에서 포켓몬 이름이나 타입 이름을 찾지 못했습니다. (예: 피카츄, 드래곤 타입)')


# ---------- 탭 ----------
tab_chat, tab_docs, tab_stats, tab_test = st.tabs(['채팅 RAG', '문서와 청크', '전체 통계', '자체 테스트'])

with tab_chat:
    q = st.chat_input('질문을 입력하세요 (예: 드래곤 타입 포켓몬은 몇 종이고 평균 공격은 얼마야?)')
    if q:
        st.session_state['q'] = q
    q = st.session_state.get('q')
    if q:
        st.markdown(f'**질문:** {q}')
        left, right = st.columns([3, 2])
        results = R.search(index, q, 3)
        with left:
            st.subheader('① 검색한 청크 3개')
            st.dataframe(pd.DataFrame([{
                '순위': i, '출처': f"{r['chunk']['file']} p.{r['chunk']['page']}", '청크 id': r['chunk']['id'],
                '점수': r['score'], '내용': r['chunk']['text']} for i, r in enumerate(results, start=1)]),
                hide_index=True, use_container_width=True)
            st.subheader('② RAG 프롬프트')
            st.caption('오른쪽 위 복사 버튼으로 복사하여 챗 AI 의 새 채팅에 붙여 넣는다.')
            st.code(R.build_prompt(q, results), language=None, wrap_lines=True)
        with right:
            st.subheader('③ 정답 확인 (CSV)')
            answer_check(q)

with tab_docs:
    st.subheader('PDF 별 쪽 수와 청크 수')
    files = sorted({p['file'] for p in pages})
    rows = [{'문서': f, '쪽 수': sum(p['file'] == f for p in pages),
             '청크 수': sum(c['file'] == f for c in chunks)} for f in files]
    rows.append({'문서': '전체', '쪽 수': len(pages), '청크 수': len(chunks)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    c1, c2 = st.columns(2)
    doc = c1.selectbox('문서', files)
    pnums = [p['page'] for p in pages if p['file'] == doc]
    pg = c2.selectbox('쪽', pnums)
    text = next(p['text'] for p in pages if p['file'] == doc and p['page'] == pg)
    st.markdown('**추출한 글**')
    st.text_area('추출한 글', text, height=180, label_visibility='collapsed')
    st.markdown('**이 쪽의 청크**')
    st.dataframe(pd.DataFrame([{'청크 id': c['id'], '글자 수': len(c['text']), '내용': c['text']}
                               for c in chunks if c['file'] == doc and c['page'] == pg]),
                 hide_index=True, use_container_width=True)
    n_rows, n_cols = index['matrix'].shape
    st.markdown(f'**색인: 청크 {n_rows}개 × 글자 조각 {n_cols}종**')

with tab_stats:
    single = int(df['타입2'].isna().sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric('포켓몬 수', f'{len(df)}종')
    c2.metric('타입이 하나인 포켓몬 수', f'{single}종')
    c3.metric('총합 평균', A.stat_stats(df, '총합')['평균'])
    c4.metric('공격과 방어의 상관계수', A.stat_corr(df, '공격', '방어'))

    g1, g2 = st.columns(2)
    with g1:
        vc = df['구분'].value_counts().reset_index()
        vc.columns = ['구분', '수']
        fig = px.pie(vc, names='구분', values='수', hole=0.5, title='구분 비율')
        st.plotly_chart(fig, use_container_width=True, key='donut_class')
    with g2:
        tc = A.type_counts(df).reset_index()
        tc.columns = ['타입', '수']
        fig = px.treemap(tc, path=['타입'], values='수', title='타입별 포켓몬 수')
        st.plotly_chart(fig, use_container_width=True, key='treemap_types')
    g3, g4 = st.columns(2)
    with g3:
        t_sel = st.selectbox('레이더에 볼 타입', A.TYPES, index=A.TYPES.index('드래곤'))
        st.markdown(f'**{t_sel} 타입 평균 대 전체 평균**')
        fig = go.Figure()
        for nm, vals in {f'{t_sel} 평균': [float(A.type_stat_mean(df, s)[t_sel]) for s in SIX],
                         '전체 평균': [A.stat_stats(df, s)['평균'] for s in SIX]}.items():
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=SIX + SIX[:1], fill='toself', name=nm))
        fig.update_layout(height=380, margin=dict(l=30, r=30, t=30, b=30), polar=dict(radialaxis=dict(tickfont=dict(size=9), angle=90)))
        st.plotly_chart(fig, use_container_width=True, key='radar_stats_tab')
    with g4:
        fig = px.scatter(df, x='공격', y='방어', color='구분', hover_name='이름', opacity=0.6,
                         title='공격 · 방어 산점도')
        st.plotly_chart(fig, use_container_width=True, key='scatter_atk_def')

with tab_test:
    st.subheader('자체 테스트 (tests/check.py · docs/pdf 의 PDF 4개 기준)')
    if st.button('자체 테스트 실행'):
        rows = run_cases(R, A, ROOT)
        passed = sum(r['ok'] for r in rows)
        st.markdown(f'### {passed}/{len(rows)} 통과')
        st.dataframe(pd.DataFrame([{'번호': r['no'], '단계': r['stage'], '판정': '통과' if r['ok'] else '실패',
                                    '확인하는 것': r['what'], '실제 결과': r['got']} for r in rows]),
                     hide_index=True, use_container_width=True, height=(len(rows) + 1) * 35 + 3)

st.divider()
st.caption(f'{TEAM} · 인공지능 개론 14주차 · 자료: PokeAPI 공개 데이터 (2026년 11월)')
