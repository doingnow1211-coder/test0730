# -*- coding: utf-8 -*-
"""
Agent Chain Simulator (Streamlit)
----------------------------------
make_chain / make_agent 구조를 웹에서 직접 만들고 테스트할 수 있는 시뮬레이터.

실행 방법:
    pip install streamlit openai numpy PyPDF2
    streamlit run agent_chain_simulator.py

기능:
1. API Key를 웹페이지 내에서 직접 입력
2. 에이전트(시스템 프롬프트) 추가/수정/삭제 + 체인(단계) 순서 편집
3. 파일 업로드 → 청크 분할 → 임베딩 생성 → RAG 검색 컨텍스트 자동 삽입
4. 최종 결과를 챗봇(st.chat_message) 형태로 확인
"""

import streamlit as st
import numpy as np
from openai import OpenAI

st.set_page_config(page_title="Agent Chain Simulator", page_icon="🔗", layout="wide")

# =========================================================
# 세션 상태 초기화
# =========================================================
def init_state():
    defaults = {
        "agents": {},          # {name: system_prompt}
        "chain_steps": [],     # [{"type": "agent"/"prompt", ...}]
        "chat_history": [],    # [{"role": "user"/"assistant", "content": str}]
        "rag_chunks": [],      # [{"text": str, "embedding": list[float], "source": str}]
        "rag_enabled": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# =========================================================
# 사이드바: API Key / 모델 설정
# =========================================================
st.sidebar.header("⚙️ 설정")
api_key = st.sidebar.text_input("OpenAI API Key", type="password", placeholder="sk-...")
model_name = st.sidebar.text_input("모델 이름", value="gpt-4o-mini")
embed_model_name = st.sidebar.text_input("임베딩 모델 이름", value="text-embedding-3-small")
top_k = st.sidebar.slider("RAG 검색 시 가져올 청크 수 (top-k)", 1, 10, 3)

st.sidebar.divider()
if st.sidebar.button("🧹 대화 기록 초기화"):
    st.session_state.chat_history = []
    st.rerun()

client = OpenAI(api_key=api_key) if api_key else None
if not api_key:
    st.sidebar.warning("API Key를 입력해야 실행할 수 있습니다.")

# =========================================================
# 원본 로직 (사용자 코드 기반) — LLM 호출 / 에이전트 / 체인
# =========================================================
def response(system: str, user: str) -> str:
    """원본 response() 함수와 동일한 구조. 스트리밍으로 받아 합쳐서 반환."""
    if client is None:
        return "[오류] 사이드바에서 API Key를 입력해주세요."
    try:
        stream = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            stream=True,
        )
        full_response = ""
        for chunk in stream:
            content = chunk.choices[0].delta.content or ""
            full_response += content
        return full_response
    except Exception as e:
        return f"[오류] {e}"

def make_agent(system_prompt: str):
    def LLM_agent(user: str) -> str:
        return response(system_prompt, user)
    return LLM_agent

def make_chain(steps):
    """
    steps: [{"type": "agent", "name": <agent_name>} | {"type": "prompt", "text": <str>}]
    원본 make_chain(*args)를 그대로 시뮬레이션.
    - agent 단계: 이전 결과를 입력으로 에이전트 실행 → 결과로 교체
    - prompt 단계: 텍스트를 앞에 덧붙임 (원본의 문자열 처리와 동일)
    """
    def chain(user_input: str) -> str:
        current = user_input
        for step in steps:
            if step["type"] == "agent":
                system_prompt = st.session_state.agents.get(step["name"], "")
                agent_fn = make_agent(system_prompt)
                current = agent_fn(current)
            elif step["type"] == "prompt":
                current = step["text"] + "\n" + current
        return current
    return chain

# =========================================================
# RAG 유틸 함수
# =========================================================
def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start <= 0:
            break
    return chunks

def read_file(uploaded_file) -> str:
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            st.error("PDF 처리를 위해 `pip install PyPDF2` 후 다시 시도하세요.")
            return ""
        reader = PdfReader(uploaded_file)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    else:
        return uploaded_file.read().decode("utf-8", errors="ignore")

def embed_texts(texts):
    resp = client.embeddings.create(model=embed_model_name, input=texts)
    return [d.embedding for d in resp.data]

def cosine_sim(a, b):
    a = np.array(a, dtype=float)
    b = np.array(b, dtype=float)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-8
    return float(np.dot(a, b) / denom)

def retrieve_context(query: str, k: int = 3) -> str:
    if not st.session_state.rag_chunks or client is None:
        return ""
    q_emb = embed_texts([query])[0]
    scored = [
        (cosine_sim(q_emb, c["embedding"]), c["text"], c["source"])
        for c in st.session_state.rag_chunks
    ]
    scored.sort(key=lambda x: x[0], reverse=True)
    top = scored[:k]
    parts = [f"[출처: {src}]\n{txt}" for _, txt, src in top]
    return "\n\n---\n\n".join(parts)

# =========================================================
# 메인 UI
# =========================================================
st.title("🔗 Agent Chain Simulator")
st.caption("make_agent / make_chain 구조를 웹에서 편집하고 챗봇으로 테스트해보세요.")

tab_agents, tab_chain, tab_rag, tab_chat = st.tabs(
    ["🤖 에이전트 관리", "🔗 체인 구성", "📎 RAG 파일", "💬 챗봇"]
)

# ---------------------------------------------------------
# 탭 1: 에이전트 관리
# ---------------------------------------------------------
with tab_agents:
    st.subheader("에이전트(시스템 프롬프트) 추가")
    with st.form("add_agent_form", clear_on_submit=True):
        new_name = st.text_input("에이전트 이름")
        new_prompt = st.text_area("시스템 프롬프트", height=150,
                                   placeholder="예: 당신은 친절한 요약 전문가입니다...")
        submitted = st.form_submit_button("추가 / 덮어쓰기")
        if submitted:
            if new_name.strip():
                st.session_state.agents[new_name.strip()] = new_prompt
                st.success(f"'{new_name}' 에이전트가 저장되었습니다.")
            else:
                st.error("에이전트 이름을 입력해주세요.")

    st.divider()
    st.write(f"### 저장된 에이전트 목록 ({len(st.session_state.agents)}개)")
    if not st.session_state.agents:
        st.info("아직 등록된 에이전트가 없습니다.")
    for name in list(st.session_state.agents.keys()):
        with st.expander(f"🤖 {name}"):
            edited = st.text_area(
                "시스템 프롬프트 수정", value=st.session_state.agents[name],
                height=120, key=f"edit_{name}",
            )
            col1, col2 = st.columns(2)
            if col1.button("저장", key=f"save_{name}"):
                st.session_state.agents[name] = edited
                st.success("저장되었습니다.")
            if col2.button("삭제", key=f"del_{name}"):
                del st.session_state.agents[name]
                st.session_state.chain_steps = [
                    s for s in st.session_state.chain_steps
                    if not (s["type"] == "agent" and s["name"] == name)
                ]
                st.rerun()

# ---------------------------------------------------------
# 탭 2: 체인 구성
# ---------------------------------------------------------
with tab_chain:
    st.subheader("체인(Chain) 구성")
    st.caption("make_chain(*args)를 시뮬레이션합니다. 순서대로 실행되며, "
               "'에이전트 호출' 단계는 LLM을 실행하고, '프롬프트 추가' 단계는 텍스트를 앞에 붙입니다.")

    step_type = st.radio("추가할 단계 유형", ["에이전트 호출", "프롬프트 텍스트 추가"], horizontal=True)

    if step_type == "에이전트 호출":
        if st.session_state.agents:
            agent_choice = st.selectbox("에이전트 선택", list(st.session_state.agents.keys()))
            if st.button("➕ 단계 추가", key="add_agent_step"):
                st.session_state.chain_steps.append({"type": "agent", "name": agent_choice})
                st.rerun()
        else:
            st.info("먼저 '에이전트 관리' 탭에서 에이전트를 추가해주세요.")
    else:
        prompt_text = st.text_area("추가할 프롬프트 텍스트", key="new_prompt_step_text")
        if st.button("➕ 단계 추가", key="add_prompt_step"):
            if prompt_text.strip():
                st.session_state.chain_steps.append({"type": "prompt", "text": prompt_text})
                st.rerun()
            else:
                st.error("텍스트를 입력해주세요.")

    st.divider()
    st.write(f"### 현재 체인 순서 ({len(st.session_state.chain_steps)}단계)")

    if not st.session_state.chain_steps:
        st.info("아직 체인 단계가 없습니다. 위에서 단계를 추가해주세요.")

    for i, step in enumerate(st.session_state.chain_steps):
        cols = st.columns([7, 1, 1, 1])
        if step["type"] == "agent":
            cols[0].markdown(f"**{i+1}. 🤖 에이전트 호출** — `{step['name']}`")
        else:
            preview = step["text"][:70] + ("..." if len(step["text"]) > 70 else "")
            cols[0].markdown(f"**{i+1}. 📝 프롬프트 추가** — {preview}")
        if cols[1].button("⬆️", key=f"up_{i}") and i > 0:
            st.session_state.chain_steps[i - 1], st.session_state.chain_steps[i] = (
                st.session_state.chain_steps[i], st.session_state.chain_steps[i - 1]
            )
            st.rerun()
        if cols[2].button("⬇️", key=f"down_{i}") and i < len(st.session_state.chain_steps) - 1:
            st.session_state.chain_steps[i + 1], st.session_state.chain_steps[i] = (
                st.session_state.chain_steps[i], st.session_state.chain_steps[i + 1]
            )
            st.rerun()
        if cols[3].button("🗑️", key=f"remove_{i}"):
            st.session_state.chain_steps.pop(i)
            st.rerun()

    if st.session_state.chain_steps:
        st.divider()
        if st.button("전체 체인 초기화"):
            st.session_state.chain_steps = []
            st.rerun()

# ---------------------------------------------------------
# 탭 3: RAG 파일 업로드
# ---------------------------------------------------------
with tab_rag:
    st.subheader("RAG용 파일 업로드")
    st.session_state.rag_enabled = st.checkbox(
        "RAG 사용 (검색된 문서 내용을 챗봇 질문에 자동으로 컨텍스트로 삽입)",
        value=st.session_state.rag_enabled,
    )

    uploaded_files = st.file_uploader(
        "파일 업로드 (.txt, .md, .pdf 지원)", type=["txt", "md", "pdf"],
        accept_multiple_files=True,
    )

    col_a, col_b = st.columns(2)
    chunk_size = col_a.number_input("청크 크기(글자 수)", min_value=200, max_value=3000, value=800, step=100)
    overlap = col_b.number_input("청크 겹침(글자 수)", min_value=0, max_value=500, value=100, step=50)

    if uploaded_files and st.button("📥 파일 처리 및 임베딩 생성"):
        if client is None:
            st.error("먼저 사이드바에서 API Key를 입력해주세요.")
        else:
            added = 0
            with st.spinner("파일을 읽고 임베딩을 생성하는 중..."):
                for f in uploaded_files:
                    text = read_file(f)
                    if not text.strip():
                        continue
                    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
                    if not chunks:
                        continue
                    embeddings = embed_texts(chunks)
                    for c, e in zip(chunks, embeddings):
                        st.session_state.rag_chunks.append(
                            {"text": c, "embedding": e, "source": f.name}
                        )
                        added += 1
            st.success(f"{added}개 청크가 추가되었습니다. (총 {len(st.session_state.rag_chunks)}개)")

    st.divider()
    st.write(f"현재 저장된 청크 수: **{len(st.session_state.rag_chunks)}**")
    if st.session_state.rag_chunks:
        sources = sorted(set(c["source"] for c in st.session_state.rag_chunks))
        st.write("등록된 파일:", ", ".join(sources))
        with st.expander("청크 미리보기 (최대 5개)"):
            for c in st.session_state.rag_chunks[:5]:
                st.markdown(f"**[{c['source']}]**")
                st.text(c["text"][:300] + ("..." if len(c["text"]) > 300 else ""))
        if st.button("🗑️ RAG 데이터 전체 삭제"):
            st.session_state.rag_chunks = []
            st.rerun()

# ---------------------------------------------------------
# 탭 4: 챗봇
# ---------------------------------------------------------
with tab_chat:
    st.subheader("💬 챗봇으로 체인 실행해보기")

    if not st.session_state.chain_steps:
        st.warning("먼저 '체인 구성' 탭에서 최소 한 단계를 추가해주세요.")

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("메시지를 입력하세요...")

    if user_input:
        st.session_state.chat_history.append({"role": "user", "content": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            if client is None:
                result = "[오류] 사이드바에서 API Key를 입력해주세요."
                st.markdown(result)
            elif not st.session_state.chain_steps:
                result = "[오류] '체인 구성' 탭에서 체인을 먼저 만들어주세요."
                st.markdown(result)
            else:
                with st.spinner("체인 실행 중..."):
                    final_input = user_input
                    # RAG: 사용자 질문 기준으로 관련 청크 검색 후 컨텍스트로 삽입
                    if st.session_state.rag_enabled and st.session_state.rag_chunks:
                        context = retrieve_context(user_input, k=top_k)
                        if context:
                            final_input = (
                                f"[참고 문서]\n{context}\n\n"
                                f"[사용자 질문]\n{user_input}"
                            )
                    chain_fn = make_chain(st.session_state.chain_steps)
                    result = chain_fn(final_input)
                st.markdown(result)

        st.session_state.chat_history.append({"role": "assistant", "content": result})
