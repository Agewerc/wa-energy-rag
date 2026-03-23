"""
WA Energy AI Assistant — RAG chat + workflow skills (Compliance, Briefing, Gap Finder).
"""

import json
import os
import streamlit as st
import chromadb
import anthropic

# =====================================================================
# Configuration
# =====================================================================
CHROMA_DIR = os.path.join(os.path.dirname(__file__), "chroma_db")
COLLECTION_NAME = "wa_energy_docs"
TOP_K = 8

CHAT_SYSTEM_PROMPT = """You are the WA Energy Assistant, an AI expert on Western Australia's energy sector.
You answer questions about grid reliability, renewable energy integration, energy regulations,
the Wholesale Electricity Market (WEM), and energy policy in Western Australia.

RULES:
- Only answer based on the provided context documents. If the context doesn't contain
  relevant information, say so honestly.
- Always cite which document(s) your answer comes from.
- Be specific and technical when appropriate, but explain clearly.
- Format your answers with markdown for readability.
- If asked about topics outside WA energy, politely redirect to your area of expertise."""

SOURCE_CATEGORIES = {
    "AEMO": {"color": "#0072CE"},
    "WA Government": {"color": "#00843D"},
    "ERA WA": {"color": "#6B2D8B"},
    "Clean Energy Council": {"color": "#78BE20"},
    "Western Power": {"color": "#E35205"},
}


# =====================================================================
# Core helpers
# =====================================================================
@st.cache_resource
def get_vector_store():
    """Load or rebuild the ChromaDB vector store. Rebuilds automatically on Streamlit Cloud."""
    if not os.path.exists(CHROMA_DIR) or not os.listdir(CHROMA_DIR):
        data_dir = os.path.join(os.path.dirname(__file__), "data")
        if os.path.exists(data_dir) and any(f.endswith(".pdf") for f in os.listdir(data_dir)):
            with st.spinner("Building vector store from PDFs (first run only)..."):
                from ingest import ingest
                ingest()
        else:
            return None
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        return client.get_collection(COLLECTION_NAME)
    except Exception:
        return None


def get_api_key():
    try:
        if "ANTHROPIC_API_KEY" in st.secrets:
            return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        pass
    try:
        from ai_credentials import anthropic_API_KEY
        return anthropic_API_KEY
    except ImportError:
        return None


def categorize_source(name: str) -> str:
    n = name.lower()
    if "aemo" in n or "western power operating" in n:
        return "AEMO"
    if "wa gov" in n:
        return "WA Government"
    if "era" in n:
        return "ERA WA"
    if "cec" in n or "clean energy" in n:
        return "Clean Energy Council"
    if "western power" in n:
        return "Western Power"
    return "Other"


def render_source_pills(sources: list[str]) -> str:
    pills = []
    for s in sources:
        cat = categorize_source(s)
        color = SOURCE_CATEGORIES.get(cat, {}).get("color", "#6B7280")
        pills.append(
            f'<span style="display:inline-block;background:{color}15;color:{color};'
            f'border:1px solid {color}40;padding:2px 10px;border-radius:12px;'
            f'font-size:0.78em;margin:2px 3px;font-weight:500;">{s}</span>'
        )
    return "".join(pills)


def format_contexts(contexts: list[dict]) -> str:
    return "\n\n---\n\n".join(
        f"[Source: {c['source']}, Page {c['page']}]\n{c['text']}" for c in contexts
    )


# =====================================================================
# Retrieval functions
# =====================================================================
def retrieve_context(collection, query: str, top_k: int = TOP_K) -> list[dict]:
    results = collection.query(query_texts=[query], n_results=top_k)
    contexts = []
    for i in range(len(results["documents"][0])):
        contexts.append({
            "text": results["documents"][0][i],
            "source": results["metadatas"][0][i].get("source_name", "Unknown"),
            "page": results["metadatas"][0][i].get("page", "?"),
            "distance": results["distances"][0][i] if results.get("distances") else None,
        })
    return contexts


def retrieve_multi_query(collection, queries: list[str], top_k_per: int = 6, max_total: int = 15) -> list[dict]:
    """Run multiple queries, merge and deduplicate results."""
    all_contexts = []
    seen = set()
    for q in queries:
        results = collection.query(query_texts=[q], n_results=top_k_per)
        for i in range(len(results["documents"][0])):
            text = results["documents"][0][i]
            key = text[:120]
            if key not in seen:
                seen.add(key)
                all_contexts.append({
                    "text": text,
                    "source": results["metadatas"][0][i].get("source_name", "Unknown"),
                    "page": results["metadatas"][0][i].get("page", "?"),
                    "distance": results["distances"][0][i],
                })
    all_contexts.sort(key=lambda x: x["distance"])
    return all_contexts[:max_total]


def retrieve_by_source(collection, query: str, top_k: int = 30) -> dict[str, list[dict]]:
    """Retrieve broadly and partition results by source category."""
    results = collection.query(query_texts=[query], n_results=top_k)
    partitioned = {}
    for i in range(len(results["documents"][0])):
        source_name = results["metadatas"][0][i].get("source_name", "Unknown")
        cat = categorize_source(source_name)
        chunk = {
            "text": results["documents"][0][i],
            "source": source_name,
            "page": results["metadatas"][0][i].get("page", "?"),
            "distance": results["distances"][0][i],
        }
        partitioned.setdefault(cat, []).append(chunk)
    return partitioned


# =====================================================================
# Claude API helpers
# =====================================================================
def ask_claude(client, question: str, contexts: list[dict], chat_history: list) -> str:
    context_str = format_contexts(contexts)
    messages = [{"role": m["role"], "content": m["content"]} for m in chat_history]
    messages.append({"role": "user", "content": f"Based on the following context documents, answer the user's question.\n\nCONTEXT:\n{context_str}\n\nQUESTION: {question}"})
    response = client.messages.create(
        model="claude-sonnet-4-5-20250929", max_tokens=2048,
        system=CHAT_SYSTEM_PROMPT, messages=messages,
    )
    return response.content[0].text


def call_claude_json(api_key: str, system_prompt: str, user_content: str, max_tokens: int = 4096):
    """Call Claude with a structured prompt, parse JSON response."""
    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model="claude-sonnet-4-5-20250929", max_tokens=max_tokens,
        system=system_prompt,
        messages=[{"role": "user", "content": user_content}],
    )
    text = response.content[0].text
    # Extract JSON from markdown code blocks if present
    if "```json" in text:
        text = text.split("```json")[1].split("```")[0]
    elif "```" in text:
        text = text.split("```")[1].split("```")[0]
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        return None  # caller handles fallback


@st.cache_data
def get_document_stats(_collection) -> dict:
    all_metadata = _collection.get(include=["metadatas"])
    sources = {}
    for meta in all_metadata["metadatas"]:
        source = meta.get("source_name", "Unknown")
        if source not in sources:
            sources[source] = {"chunks": 0, "pages": set()}
        sources[source]["chunks"] += 1
        sources[source]["pages"].add(meta.get("page", 0))
    return {
        name: {"chunks": info["chunks"], "pages": len(info["pages"])}
        for name, info in sorted(sources.items())
    }


# =====================================================================
# SKILL 1: Compliance Checker
# =====================================================================
COMPLIANCE_PROMPT = """You are a WA Energy Regulatory Compliance Analyst reviewing a proposed energy project against Western Australian regulatory requirements.

PROJECT:
- Type: {project_type}
- Capacity: {capacity_mw} MW
- Grid: {grid}
- Details: {details}

Based ONLY on the provided context, produce a compliance assessment as JSON:
{{
  "summary": "2-3 sentence overall assessment",
  "overall_risk": "LOW|MEDIUM|HIGH",
  "requirements": [
    {{
      "category": "e.g. WEM Registration, Technical Standards, Capacity Certification, Compliance Reporting",
      "requirement": "Brief description",
      "status": "LIKELY COMPLIANT|ACTION REQUIRED|REQUIRES REVIEW|NOT APPLICABLE",
      "detail": "Explanation referencing the source document",
      "source": "Document name and page",
      "priority": "HIGH|MEDIUM|LOW"
    }}
  ],
  "next_steps": ["Step 1", "Step 2", "Step 3"]
}}

Rules:
- Only cite requirements found in context documents
- Aim for 6-10 requirements across different categories
- Order by priority (HIGH first)
- If context is insufficient for a category, note it explicitly"""


def render_compliance_checker(collection, api_key):
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0F2B46,#1A4D6E);border-radius:12px;
    padding:1.5rem 2rem;color:white;margin-bottom:1.5rem;">
        <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.06em;opacity:0.7;">Workflow</div>
        <div style="font-size:1.3rem;font-weight:700;">🔍 Compliance Checker</div>
        <div style="font-size:0.88rem;opacity:0.85;margin-top:4px;">
            Describe your energy project and we'll check it against WA regulatory requirements across 25 official documents.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("compliance_form"):
        col1, col2 = st.columns(2)
        with col1:
            project_type = st.selectbox("Project Type", [
                "Solar Farm (>5MW)", "Wind Farm", "Battery Storage (BESS)",
                "Gas Peaker", "Hybrid Renewable + Storage", "Demand-Side Facility", "Other",
            ])
            capacity_mw = st.number_input("Capacity (MW)", min_value=1, max_value=2000, value=100)
        with col2:
            grid = st.selectbox("Grid Connection", [
                "SWIS (South West Interconnected System)",
                "NWIS (North West Interconnected System)",
                "Off-Grid / Microgrid",
            ])
        details = st.text_area("Additional Details (optional)", placeholder="e.g. Planning to participate in reserve capacity market, commissioning Q3 2025", height=80)
        submitted = st.form_submit_button("Run Compliance Check", type="primary", use_container_width=True)

    if submitted:
        with st.spinner("Analysing regulatory requirements across 25 documents..."):
            queries = [
                f"WEM registration requirements {project_type} {capacity_mw}MW",
                f"technical compliance standards generator performance {project_type}",
                f"reserve capacity certification requirements {grid}",
                f"ERA compliance reporting obligations electricity licence",
                f"power system security requirements {grid}",
            ]
            if details:
                queries.append(details)
            contexts = retrieve_multi_query(collection, queries)
            context_str = format_contexts(contexts)

            prompt = COMPLIANCE_PROMPT.format(
                project_type=project_type, capacity_mw=capacity_mw,
                grid=grid, details=details or "None provided",
            )
            result = call_claude_json(api_key, prompt, f"REGULATORY CONTEXT:\n{context_str}")

        if result is None:
            st.error("Could not parse structured response. Please try again.")
            return

        # --- Render report ---
        risk = result.get("overall_risk", "MEDIUM")
        risk_colors = {"LOW": "#10B981", "MEDIUM": "#F59E0B", "HIGH": "#EF4444"}
        rc = risk_colors.get(risk, "#F59E0B")

        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#0F2B46,#1A4D6E);border-radius:12px;
        padding:1.5rem 2rem;color:white;margin:1rem 0;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <div>
                    <div style="font-size:0.72rem;opacity:0.6;text-transform:uppercase;letter-spacing:0.05em;">Assessment Result</div>
                    <div style="font-size:1.1rem;font-weight:700;">{project_type} — {capacity_mw} MW on {grid.split('(')[0].strip()}</div>
                </div>
                <div style="background:{rc};padding:6px 18px;border-radius:20px;font-weight:700;font-size:0.85rem;">
                    {risk} RISK</div>
            </div>
            <div style="margin-top:0.8rem;font-size:0.9rem;opacity:0.9;">{result.get('summary','')}</div>
        </div>
        """, unsafe_allow_html=True)

        # Status counts
        reqs = result.get("requirements", [])
        status_counts = {}
        for r in reqs:
            s = r.get("status", "REQUIRES REVIEW")
            status_counts[s] = status_counts.get(s, 0) + 1

        status_cfg = {
            "LIKELY COMPLIANT": ("#10B981", "✓"),
            "ACTION REQUIRED": ("#F59E0B", "!"),
            "REQUIRES REVIEW": ("#3B82F6", "?"),
            "NOT APPLICABLE": ("#9CA3AF", "—"),
        }
        metric_html = '<div style="display:flex;gap:8px;margin:12px 0;">'
        for status, (color, icon) in status_cfg.items():
            count = status_counts.get(status, 0)
            metric_html += f"""
            <div style="flex:1;background:{color}10;border:1px solid {color}30;border-radius:10px;
            padding:10px;text-align:center;">
                <div style="font-size:1.3rem;font-weight:700;color:{color};">{count}</div>
                <div style="font-size:0.68rem;color:{color};font-weight:600;">{status}</div>
            </div>"""
        metric_html += '</div>'
        st.markdown(metric_html, unsafe_allow_html=True)

        # Requirements list
        for r in reqs:
            s = r.get("status", "REQUIRES REVIEW")
            color, icon = status_cfg.get(s, ("#6B7280", "?"))
            priority = r.get("priority", "MEDIUM")
            pri_colors = {"HIGH": "#EF4444", "MEDIUM": "#F59E0B", "LOW": "#6B7280"}
            pc = pri_colors.get(priority, "#6B7280")
            st.markdown(f"""
            <div style="border-left:3px solid {color};padding:12px 16px;margin:8px 0;
            background:#FAFBFC;border-radius:0 8px 8px 0;">
                <div style="display:flex;justify-content:space-between;align-items:start;gap:8px;">
                    <div>
                        <span style="font-size:0.72rem;color:{pc};font-weight:700;text-transform:uppercase;">{priority}</span>
                        <span style="font-size:0.72rem;color:#94A3B8;"> · {r.get('category','')}</span>
                        <div style="font-weight:600;font-size:0.9rem;margin-top:2px;">{r.get('requirement','')}</div>
                    </div>
                    <span style="background:{color}15;color:{color};padding:3px 10px;white-space:nowrap;
                    border-radius:12px;font-size:0.72rem;font-weight:700;flex-shrink:0;">{s}</span>
                </div>
                <div style="font-size:0.85rem;color:#475569;margin-top:6px;">{r.get('detail','')}</div>
                <div style="font-size:0.72rem;color:#94A3B8;margin-top:4px;">📄 {r.get('source','')}</div>
            </div>
            """, unsafe_allow_html=True)

        # Next steps
        next_steps = result.get("next_steps", [])
        if next_steps:
            st.markdown("#### Recommended Next Steps")
            for i, step in enumerate(next_steps, 1):
                st.markdown(f"**{i}.** {step}")

        # Sources
        all_sources = list(dict.fromkeys(c["source"] for c in contexts))
        st.markdown(f'<div class="sources-row"><span class="sources-label">Documents analysed:</span>{render_source_pills(all_sources)}</div>', unsafe_allow_html=True)


# =====================================================================
# SKILL 2: Policy Briefing Generator
# =====================================================================
BRIEFING_PROMPT = """You are a senior energy policy analyst preparing a briefing for a {audience} audience on "{topic}" in Western Australia.

Depth: {depth}

Based ONLY on the provided context, produce a policy briefing as JSON:
{{
  "title": "Briefing title",
  "executive_summary": "3-4 sentence summary tailored to the audience",
  "key_findings": [
    {{"finding": "Key point", "significance": "Why it matters for this audience", "source": "Document name"}}
  ],
  "current_state": "Current status paragraph",
  "timeline": [
    {{"date": "Year or period", "event": "What happened or is planned"}}
  ],
  "risks": ["Risk 1", "Risk 2"],
  "opportunities": ["Opportunity 1", "Opportunity 2"],
  "recommendations": ["Recommendation 1", "Recommendation 2"],
  "sources_used": ["Document 1", "Document 2"]
}}

Rules:
- Tailor language to {audience} audience
- For Quick Summary: 2-3 key findings, brief current_state, 1-2 recommendations
- For Standard: all sections with moderate detail
- For Deep Dive: maximum detail from available context
- Only include information found in context documents
- Note limitations where context is thin"""


def render_policy_briefing(collection, api_key):
    st.markdown("""
    <div style="background:linear-gradient(135deg,#1a365d,#2d5a87);border-radius:12px;
    padding:1.5rem 2rem;color:white;margin-bottom:1.5rem;">
        <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.06em;opacity:0.7;">Workflow</div>
        <div style="font-size:1.3rem;font-weight:700;">📊 Policy Briefing Generator</div>
        <div style="font-size:0.88rem;opacity:0.85;margin-top:4px;">
            Generate a structured executive briefing on any WA energy topic, tailored to your audience.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("briefing_form"):
        topic = st.text_input("Topic", placeholder="e.g. Battery storage policy in WA, DER integration, WEM capacity market reform")
        col1, col2 = st.columns(2)
        with col1:
            audience = st.selectbox("Audience", [
                "Executive / Board", "Technical / Engineering",
                "Regulatory / Legal", "Government / Policy", "Investor / Financial",
            ])
        with col2:
            depth = st.selectbox("Depth", [
                "Quick Summary (1 min read)",
                "Standard Briefing (3 min read)",
                "Deep Dive (5 min read)",
            ])
        submitted = st.form_submit_button("Generate Briefing", type="primary", use_container_width=True)

    if submitted and topic:
        with st.spinner(f"Researching '{topic}' across 25 documents..."):
            queries = [
                topic,
                f"{topic} policy framework Western Australia regulation",
                f"{topic} current status implementation timeline WA",
            ]
            n_map = {"Quick Summary (1 min read)": 8, "Standard Briefing (3 min read)": 12, "Deep Dive (5 min read)": 18}
            contexts = retrieve_multi_query(collection, queries, top_k_per=8, max_total=n_map[depth])
            context_str = format_contexts(contexts)

            prompt = BRIEFING_PROMPT.format(topic=topic, audience=audience, depth=depth)
            result = call_claude_json(api_key, prompt, f"CONTEXT DOCUMENTS:\n{context_str}")

        if result is None:
            st.error("Could not parse structured response. Please try again.")
            return

        # --- Render briefing ---
        # Header
        audience_icons = {"Executive / Board": "💼", "Technical / Engineering": "🔧", "Regulatory / Legal": "⚖️", "Government / Policy": "🏛️", "Investor / Financial": "📈"}
        icon = audience_icons.get(audience, "📊")
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#1a365d,#2d5a87);border-radius:12px;
        padding:1.8rem 2rem;color:white;margin:1rem 0 1.5rem 0;">
            <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.08em;opacity:0.6;">Policy Briefing</div>
            <div style="font-size:1.3rem;font-weight:700;margin:4px 0 12px 0;">{result.get('title', topic)}</div>
            <div style="display:flex;gap:10px;">
                <span style="background:rgba(255,255,255,0.15);padding:4px 12px;border-radius:16px;font-size:0.75rem;">
                    {icon} {audience}</span>
                <span style="background:rgba(255,255,255,0.15);padding:4px 12px;border-radius:16px;font-size:0.75rem;">
                    {depth.split('(')[0].strip()}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Executive Summary
        st.markdown(f"""
        <div style="background:#EFF6FF;border:1px solid #BFDBFE;border-radius:10px;padding:1.2rem;margin-bottom:1.2rem;">
            <div style="font-weight:700;font-size:0.82rem;color:#1E40AF;margin-bottom:6px;">EXECUTIVE SUMMARY</div>
            <div style="font-size:0.95rem;color:#1E3A5F;line-height:1.65;">{result.get('executive_summary','')}</div>
        </div>
        """, unsafe_allow_html=True)

        # Key Findings
        findings = result.get("key_findings", [])
        if findings:
            st.markdown("#### Key Findings")
            for i, f in enumerate(findings, 1):
                st.markdown(f"""
                <div style="display:flex;gap:12px;padding:12px;margin:6px 0;border-radius:8px;
                background:#FAFBFC;border:1px solid #E2E8F0;">
                    <div style="background:#2E86AB;color:white;width:28px;height:28px;border-radius:50%;
                    display:flex;align-items:center;justify-content:center;font-weight:700;font-size:0.85rem;flex-shrink:0;">{i}</div>
                    <div>
                        <div style="font-weight:600;font-size:0.9rem;">{f.get('finding','')}</div>
                        <div style="font-size:0.82rem;color:#64748B;margin-top:2px;">{f.get('significance','')}</div>
                        <div style="font-size:0.72rem;color:#94A3B8;margin-top:2px;">📄 {f.get('source','')}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        # Current State
        current = result.get("current_state", "")
        if current:
            st.markdown("#### Current State")
            st.markdown(current)

        # Timeline
        timeline = result.get("timeline", [])
        if timeline:
            st.markdown("#### Timeline")
            for item in timeline:
                st.markdown(f"""
                <div style="display:flex;gap:16px;padding:6px 0;">
                    <div style="width:100px;flex-shrink:0;font-weight:600;font-size:0.82rem;color:#2E86AB;text-align:right;">{item.get('date','')}</div>
                    <div style="width:2px;background:#CBD5E1;position:relative;">
                        <div style="width:10px;height:10px;background:#2E86AB;border-radius:50%;position:absolute;top:3px;left:-4px;"></div>
                    </div>
                    <div style="font-size:0.88rem;color:#334155;">{item.get('event','')}</div>
                </div>
                """, unsafe_allow_html=True)

        # Risks & Opportunities
        risks = result.get("risks", [])
        opps = result.get("opportunities", [])
        if risks or opps:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### ⚠️ Risks")
                for r in risks:
                    st.markdown(f'<div style="padding:6px 10px;margin:4px 0;background:#FEF2F2;border-radius:6px;font-size:0.88rem;color:#991B1B;border-left:3px solid #EF4444;">{r}</div>', unsafe_allow_html=True)
            with col2:
                st.markdown("#### 🟢 Opportunities")
                for o in opps:
                    st.markdown(f'<div style="padding:6px 10px;margin:4px 0;background:#F0FDF4;border-radius:6px;font-size:0.88rem;color:#166534;border-left:3px solid #10B981;">{o}</div>', unsafe_allow_html=True)

        # Recommendations
        recs = result.get("recommendations", [])
        if recs:
            st.markdown("#### Recommendations")
            for i, rec in enumerate(recs, 1):
                st.markdown(f"**{i}.** {rec}")

        # Sources
        src = result.get("sources_used", [])
        if src:
            st.markdown(f'<div class="sources-row" style="margin-top:16px;"><span class="sources-label">Sources consulted:</span>{render_source_pills(src)}</div>', unsafe_allow_html=True)


# =====================================================================
# SKILL 3: Regulatory Gap Finder
# =====================================================================
CROSSREF_PROMPT = """You are a regulatory analyst performing a cross-reference analysis of how different Western Australian energy authorities address: "{topic}".

Sources being compared: {sources}

The context below is organized by source authority. Analyse and produce JSON:
{{
  "topic": "{topic}",
  "source_perspectives": [
    {{
      "source": "Authority name",
      "position": "How this source addresses the topic (2-3 sentences)",
      "key_provisions": ["Requirement or statement 1", "..."],
      "refs": ["Document, Page X"]
    }}
  ],
  "alignment": [
    {{
      "aspect": "Specific aspect (e.g. 'Minimum capacity threshold')",
      "aligned": true,
      "by_source": {{"AEMO": "What AEMO says", "ERA WA": "What ERA says"}},
      "note": "Important nuance"
    }}
  ],
  "gaps": [
    {{
      "gap": "Description of regulatory gap",
      "affected": ["Source that doesn't address this"],
      "implication": "Why it matters",
      "severity": "HIGH|MEDIUM|LOW"
    }}
  ],
  "conflicts": [
    {{
      "area": "Area of overlap or conflict",
      "sources": ["Source 1", "Source 2"],
      "nature": "OVERLAP|CONFLICT|AMBIGUITY",
      "detail": "Explanation"
    }}
  ],
  "recommendation": "Summary recommendation for stakeholders"
}}

Rules:
- Only use information from the provided context
- If a source has no content on an aspect, note the gap explicitly
- Be precise about document references
- Identify 2-4 alignment aspects"""


def render_gap_finder(collection, api_key):
    st.markdown("""
    <div style="background:linear-gradient(135deg,#312e81,#4c1d95);border-radius:12px;
    padding:1.5rem 2rem;color:white;margin-bottom:1.5rem;">
        <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.06em;opacity:0.7;">Workflow</div>
        <div style="font-size:1.3rem;font-weight:700;">⚖️ Regulatory Gap Finder</div>
        <div style="font-size:0.88rem;opacity:0.85;margin-top:4px;">
            Cross-reference how different WA energy authorities address a topic. Find gaps, overlaps, and conflicts.</div>
    </div>
    """, unsafe_allow_html=True)

    with st.form("crossref_form"):
        topic = st.text_input("Topic to cross-reference", placeholder="e.g. Reserve capacity obligations, Battery storage requirements, Generator compliance")
        selected = st.multiselect(
            "Sources to compare (select 2+)",
            ["AEMO", "ERA WA", "WA Government", "Clean Energy Council"],
            default=["AEMO", "ERA WA"],
        )
        submitted = st.form_submit_button("Find Gaps", type="primary", use_container_width=True)

    if submitted and topic and len(selected) >= 2:
        with st.spinner(f"Cross-referencing '{topic}' across {', '.join(selected)}..."):
            partitioned = retrieve_by_source(collection, topic)

            # Build source-grouped context string
            source_context_parts = []
            for cat in selected:
                chunks = partitioned.get(cat, [])
                if chunks:
                    section = f"\n=== {cat} ===\n"
                    section += "\n---\n".join(f"[{c['source']}, Page {c['page']}]\n{c['text']}" for c in chunks[:8])
                    source_context_parts.append(section)
                else:
                    source_context_parts.append(f"\n=== {cat} ===\nNo relevant documents found for this source.\n")

            full_context = "\n\n".join(source_context_parts)
            prompt = CROSSREF_PROMPT.format(topic=topic, sources=", ".join(selected))
            result = call_claude_json(api_key, prompt, f"SOURCE-ORGANIZED CONTEXT:\n{full_context}")

        if result is None:
            st.error("Could not parse structured response. Please try again.")
            return

        # --- Render report ---
        # Header
        source_pills = " ".join(
            f'<span style="background:{SOURCE_CATEGORIES.get(s,{}).get("color","#6B7280")}20;'
            f'color:{SOURCE_CATEGORIES.get(s,{}).get("color","#6B7280")};padding:4px 14px;'
            f'border-radius:16px;font-size:0.8rem;font-weight:600;">{s}</span>'
            for s in selected
        )
        st.markdown(f"""
        <div style="background:linear-gradient(135deg,#312e81,#4c1d95);border-radius:12px;
        padding:1.8rem 2rem;color:white;margin:1rem 0 1.5rem 0;">
            <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.08em;opacity:0.6;">Cross-Reference Analysis</div>
            <div style="font-size:1.3rem;font-weight:700;margin:4px 0 12px 0;">{result.get('topic', topic)}</div>
            <div style="display:flex;gap:8px;flex-wrap:wrap;">{source_pills}</div>
        </div>
        """, unsafe_allow_html=True)

        # Source perspectives - side by side
        perspectives = result.get("source_perspectives", [])
        if perspectives:
            st.markdown("#### How Each Authority Addresses This")
            cols = st.columns(len(perspectives))
            for col, p in zip(cols, perspectives):
                cat_color = SOURCE_CATEGORIES.get(p.get("source", ""), {}).get("color", "#6B7280")
                provisions_html = "".join(f"<li style='font-size:0.8rem;margin:3px 0;'>{prov}</li>" for prov in p.get("key_provisions", []))
                with col:
                    st.markdown(f"""
                    <div style="border-top:3px solid {cat_color};background:#FAFBFC;border-radius:0 0 10px 10px;padding:16px;min-height:220px;">
                        <div style="font-weight:700;color:{cat_color};font-size:0.95rem;margin-bottom:8px;">{p.get('source','')}</div>
                        <div style="font-size:0.85rem;color:#334155;line-height:1.5;margin-bottom:8px;">{p.get('position','')}</div>
                        <ul style="padding-left:16px;margin:0;">{provisions_html}</ul>
                    </div>
                    """, unsafe_allow_html=True)

        # Alignment Matrix
        alignment = result.get("alignment", [])
        if alignment:
            st.markdown("#### Alignment Matrix")
            for item in alignment:
                aligned = item.get("aligned", True)
                badge_color = "#10B981" if aligned else "#EF4444"
                badge_text = "ALIGNED" if aligned else "DIVERGENT"
                st.markdown(f"""
                <div style="border:1px solid #E2E8F0;border-radius:10px;padding:14px 16px;margin:8px 0;">
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                        <span style="font-weight:600;font-size:0.95rem;">{item.get('aspect','')}</span>
                        <span style="background:{badge_color}15;color:{badge_color};padding:3px 12px;
                        border-radius:12px;font-size:0.72rem;font-weight:700;">{badge_text}</span>
                    </div>
                """, unsafe_allow_html=True)
                for source, detail in item.get("by_source", {}).items():
                    sc = SOURCE_CATEGORIES.get(source, {}).get("color", "#6B7280")
                    st.markdown(f"""
                    <div style="margin:4px 0 4px 16px;padding:6px 12px;border-left:2px solid {sc};font-size:0.85rem;color:#475569;">
                        <strong style="color:{sc};">{source}:</strong> {detail}</div>
                    """, unsafe_allow_html=True)
                note = item.get("note", "")
                if note:
                    st.markdown(f'<div style="margin:4px 16px 0;font-size:0.8rem;color:#94A3B8;font-style:italic;">💡 {note}</div>', unsafe_allow_html=True)
                st.markdown("</div>", unsafe_allow_html=True)

        # Gaps
        gaps = result.get("gaps", [])
        if gaps:
            st.markdown("#### Regulatory Gaps Identified")
            for gap in gaps:
                sev = gap.get("severity", "MEDIUM")
                sev_colors = {"HIGH": "#EF4444", "MEDIUM": "#F59E0B", "LOW": "#6B7280"}
                sc = sev_colors.get(sev, "#6B7280")
                bg = {"HIGH": "#FEF2F2", "MEDIUM": "#FFFBEB", "LOW": "#F8FAFC"}.get(sev, "#F8FAFC")
                border = {"HIGH": "#FECACA", "MEDIUM": "#FDE68A", "LOW": "#E2E8F0"}.get(sev, "#E2E8F0")
                st.markdown(f"""
                <div style="background:{bg};border:1px solid {border};border-radius:10px;padding:14px;margin:8px 0;">
                    <div style="display:flex;justify-content:space-between;align-items:start;">
                        <span style="font-weight:600;color:#1A1A2E;font-size:0.9rem;">{gap.get('gap','')}</span>
                        <span style="background:{sc};color:white;padding:2px 10px;border-radius:12px;
                        font-size:0.72rem;font-weight:700;flex-shrink:0;">{sev}</span>
                    </div>
                    <div style="font-size:0.85rem;color:#475569;margin-top:6px;">{gap.get('implication','')}</div>
                    <div style="font-size:0.75rem;color:#94A3B8;margin-top:4px;">Affected: {', '.join(gap.get('affected',[]))}</div>
                </div>
                """, unsafe_allow_html=True)

        # Conflicts
        conflicts = result.get("conflicts", [])
        if conflicts:
            st.markdown("#### Overlaps & Conflicts")
            nature_colors = {"OVERLAP": "#3B82F6", "CONFLICT": "#EF4444", "AMBIGUITY": "#F59E0B"}
            for c in conflicts:
                nc = nature_colors.get(c.get("nature", ""), "#6B7280")
                st.markdown(f"""
                <div style="padding:12px 16px;border-left:3px solid {nc};background:#FAFBFC;border-radius:0 8px 8px 0;margin:6px 0;">
                    <span style="font-size:0.72rem;background:{nc}20;color:{nc};padding:2px 8px;border-radius:10px;font-weight:600;">{c.get('nature','')}</span>
                    <div style="font-weight:600;margin-top:6px;">{c.get('area','')}</div>
                    <div style="font-size:0.85rem;color:#475569;margin-top:4px;">{c.get('detail','')}</div>
                </div>
                """, unsafe_allow_html=True)

        # Recommendation
        rec = result.get("recommendation", "")
        if rec:
            st.markdown(f"""
            <div style="background:#F0FDF4;border:1px solid #BBF7D0;border-radius:10px;padding:1.2rem;margin-top:1rem;">
                <div style="font-weight:700;font-size:0.82rem;color:#166534;margin-bottom:6px;">RECOMMENDATION</div>
                <div style="font-size:0.92rem;color:#14532D;line-height:1.6;">{rec}</div>
            </div>
            """, unsafe_allow_html=True)

    elif submitted and len(selected) < 2:
        st.warning("Please select at least 2 sources to compare.")


# =====================================================================
# Streamlit App Layout
# =====================================================================

st.set_page_config(
    page_title="WA Energy AI Assistant",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Global CSS ---
st.markdown("""
<style>
    .block-container { max-width: 960px; padding-top: 1rem; }
    section[data-testid="stSidebar"] { width: 340px !important; }
    section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

    .hero {
        background: linear-gradient(135deg, #0F2B46 0%, #1A4D6E 50%, #2E86AB 100%);
        border-radius: 16px; padding: 2rem 2.5rem; margin-bottom: 1rem;
        color: white; position: relative; overflow: hidden;
    }
    .hero::before {
        content: ""; position: absolute; top: -50%; right: -20%;
        width: 400px; height: 400px;
        background: radial-gradient(circle, rgba(255,255,255,0.06) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero h1 { font-size: 1.85rem; font-weight: 700; margin: 0 0 0.3rem 0; letter-spacing: -0.02em; }
    .hero p { font-size: 0.95rem; opacity: 0.85; margin: 0; line-height: 1.5; }
    .hero-badge {
        display: inline-block; background: rgba(255,255,255,0.15);
        backdrop-filter: blur(4px); border: 1px solid rgba(255,255,255,0.2);
        border-radius: 20px; padding: 4px 14px; font-size: 0.75rem;
        font-weight: 600; letter-spacing: 0.04em; margin-bottom: 0.8rem; color: #A8DAEF;
    }

    .sidebar-header { font-size: 0.7rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.08em; color: #6B7280; margin: 1rem 0 0.5rem 0; }
    .sidebar-metric-row { display: flex; gap: 8px; margin-bottom: 12px; }
    .sidebar-metric {
        flex: 1; background: linear-gradient(135deg, #F8FAFC, #EEF2F7);
        border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 14px; text-align: center;
    }
    .sidebar-metric .value { font-size: 1.4rem; font-weight: 700; color: #1A4D6E; line-height: 1; }
    .sidebar-metric .label { font-size: 0.7rem; color: #6B7280; margin-top: 2px; text-transform: uppercase; letter-spacing: 0.04em; }
    .source-category {
        display: flex; align-items: center; gap: 8px; padding: 8px 12px;
        border-radius: 8px; margin: 4px 0; background: #F8FAFC; border: 1px solid #E2E8F0;
        font-size: 0.85rem; font-weight: 500; color: #334155;
    }
    .source-category .dot { width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0; }
    .source-category .count { margin-left: auto; font-size: 0.75rem; color: #94A3B8; font-weight: 600; }

    [data-testid="stChatMessage"] { border-radius: 12px; border: 1px solid #F1F5F9; }
    .sources-row { display: flex; flex-wrap: wrap; align-items: center; gap: 2px; margin-top: 8px; padding-top: 8px; border-top: 1px solid #F1F5F9; }
    .sources-label { font-size: 0.75rem; color: #94A3B8; font-weight: 600; margin-right: 4px; }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; background: #F1F5F9; padding: 4px; border-radius: 12px; }
    .stTabs [data-baseweb="tab"] { border-radius: 8px; padding: 8px 20px; font-weight: 600; font-size: 0.85rem; }
    .stTabs [aria-selected="true"] { background: white; box-shadow: 0 1px 3px rgba(0,0,0,0.08); }

    .app-footer { text-align: center; padding: 2rem 0 1rem 0; border-top: 1px solid #F1F5F9; margin-top: 2rem; font-size: 0.8rem; color: #94A3B8; }
    .app-footer a { color: #2E86AB; text-decoration: none; }

    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
</style>
""", unsafe_allow_html=True)

# Session state
if "messages" not in st.session_state:
    st.session_state.messages = []

collection = get_vector_store()

# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:10px;margin-bottom:4px;">
        <div style="font-size:1.5rem;">📚</div>
        <div>
            <div style="font-size:1.05rem;font-weight:700;color:#1A4D6E;">Knowledge Base</div>
            <div style="font-size:0.75rem;color:#94A3B8;">Document Explorer</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    if collection is None:
        st.error("Vector store not found. Run `python ingest.py` first.")
    else:
        total_chunks = collection.count()
        doc_stats = get_document_stats(collection)
        total_docs = len(doc_stats)
        total_pages = sum(s["pages"] for s in doc_stats.values())

        st.markdown(f"""
        <div class="sidebar-metric-row">
            <div class="sidebar-metric"><div class="value">{total_docs}</div><div class="label">Documents</div></div>
            <div class="sidebar-metric"><div class="value">{total_pages:,}</div><div class="label">Pages</div></div>
            <div class="sidebar-metric"><div class="value">{total_chunks:,}</div><div class="label">Chunks</div></div>
        </div>
        """, unsafe_allow_html=True)

        categorized = {}
        for name, stats in doc_stats.items():
            cat = categorize_source(name)
            categorized.setdefault(cat, []).append((name, stats))

        st.markdown('<div class="sidebar-header">Sources</div>', unsafe_allow_html=True)

        for cat_name, cat_info in SOURCE_CATEGORIES.items():
            if cat_name not in categorized:
                continue
            docs_in_cat = categorized[cat_name]
            color = cat_info["color"]
            st.markdown(f"""
            <div class="source-category">
                <div class="dot" style="background:{color};"></div>
                {cat_name}
                <div class="count">{len(docs_in_cat)} docs</div>
            </div>
            """, unsafe_allow_html=True)
            with st.expander(f"View {cat_name} documents", expanded=False):
                for name, stats in docs_in_cat:
                    short = name.replace("AEMO ", "").replace("WA Gov ", "").replace("CEC ", "").replace("ERA ", "")
                    st.markdown(f"<div style='font-size:0.8rem;padding:4px 0;color:#475569;'>&nbsp;&nbsp;{short} <span style='color:#94A3B8;font-size:0.72rem;'>({stats['pages']}p / {stats['chunks']}c)</span></div>", unsafe_allow_html=True)

    st.markdown("""
    <div style="margin-top:2rem;padding-top:1rem;border-top:1px solid #F1F5F9;font-size:0.72rem;color:#94A3B8;line-height:1.6;">
        <strong style="color:#64748B;">Built with</strong><br>
        Claude Sonnet 4.5 &middot; LangChain &middot; ChromaDB<br>
        <strong style="color:#64748B;">Data from</strong><br>
        AEMO &middot; Energy Policy WA &middot; ERA WA &middot; CEC
    </div>
    """, unsafe_allow_html=True)


# =====================================================================
# Main Content
# =====================================================================

# Hero
st.markdown("""
<div class="hero">
    <div class="hero-badge">RAG-POWERED AI ASSISTANT</div>
    <h1>⚡ WA Energy Assistant</h1>
    <p>Ask questions, check compliance, generate policy briefings, and find regulatory gaps<br>
    — all backed by 25 official WA energy documents.</p>
</div>
""", unsafe_allow_html=True)

# Prerequisites
api_key = get_api_key()
if not api_key:
    st.error("No API key found. Set ANTHROPIC_API_KEY in Streamlit secrets or ai_credentials.py.")
    st.stop()
if collection is None:
    st.warning("No documents indexed yet. Run the ingestion pipeline first.")
    st.stop()

# --- Tabs ---
tab_chat, tab_compliance, tab_briefing, tab_crossref, tab_arch = st.tabs([
    "💬 Chat",
    "🔍 Compliance Checker",
    "📊 Policy Briefing",
    "⚖️ Gap Finder",
    "🏗️ Architecture",
])

# --- Tab 1: Chat ---
with tab_chat:
    if not st.session_state.messages:
        st.markdown('<div style="font-size:0.85rem;color:#64748B;font-weight:600;margin-bottom:4px;">Try one of these questions:</div>', unsafe_allow_html=True)
        examples = [
            {"icon": "🔌", "text": "What are the key reliability standards for the WA Wholesale Electricity Market?"},
            {"icon": "☀️", "text": "How is Western Australia integrating renewable energy into the SWIS?"},
            {"icon": "📋", "text": "What is the WA Energy Transformation Strategy?"},
            {"icon": "🔋", "text": "What role does battery storage play in WA's energy future?"},
        ]
        cols = st.columns(2)
        for i, q in enumerate(examples):
            with cols[i % 2]:
                if st.button(f"{q['icon']}  {q['text']}", key=f"ex_{i}", use_container_width=True):
                    st.session_state.messages.append({"role": "user", "content": q["text"]})
                    st.rerun()

    # Pending query detection
    pending_query = None
    if st.session_state.messages and st.session_state.messages[-1]["role"] == "user":
        pending_query = st.session_state.messages[-1]["content"]

    # Chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"], avatar="⚡" if message["role"] == "assistant" else None):
            st.markdown(message["content"])
            if "sources" in message and message["sources"]:
                st.markdown(f'<div class="sources-row"><span class="sources-label">Sources:</span>{render_source_pills(message["sources"])}</div>', unsafe_allow_html=True)

    # Chat input
    if prompt := st.chat_input("Ask about WA energy policy, grid reliability, regulations..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        pending_query = prompt
        with st.chat_message("user"):
            st.markdown(prompt)

    # Process pending
    if pending_query and (not st.session_state.messages or st.session_state.messages[-1]["role"] != "assistant"):
        with st.chat_message("assistant", avatar="⚡"):
            with st.spinner("Searching documents..."):
                contexts = retrieve_context(collection, pending_query)
                sources = list(dict.fromkeys(c["source"] for c in contexts))
                history = st.session_state.messages[-7:-1] if len(st.session_state.messages) > 1 else []
                client = anthropic.Anthropic(api_key=api_key)
                response = ask_claude(client, pending_query, contexts, history)
            st.markdown(response)
            st.markdown(f'<div class="sources-row"><span class="sources-label">Sources:</span>{render_source_pills(sources)}</div>', unsafe_allow_html=True)
        st.session_state.messages.append({"role": "assistant", "content": response, "sources": sources})
        st.rerun()

# --- Tab 2: Compliance Checker ---
with tab_compliance:
    render_compliance_checker(collection, api_key)

# --- Tab 3: Policy Briefing ---
with tab_briefing:
    render_policy_briefing(collection, api_key)

# --- Tab 4: Gap Finder ---
with tab_crossref:
    render_gap_finder(collection, api_key)

# --- Tab 5: Architecture ---
with tab_arch:
    # ---- Current MVP Architecture ----
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0F2B46 0%,#1A4D6E 50%,#2E86AB 100%);
    border-radius:14px;padding:2rem 2.5rem;color:white;margin-bottom:2rem;position:relative;overflow:hidden;">
        <div style="position:absolute;top:-60%;right:-15%;width:450px;height:450px;
        background:radial-gradient(circle,rgba(255,255,255,0.04) 0%,transparent 70%);border-radius:50%;"></div>
        <div style="font-size:0.7rem;text-transform:uppercase;letter-spacing:0.08em;opacity:0.6;margin-bottom:6px;">Technical Overview</div>
        <div style="font-size:1.6rem;font-weight:700;letter-spacing:-0.02em;">System Architecture</div>
        <div style="font-size:0.92rem;opacity:0.8;margin-top:6px;line-height:1.5;">
            Current MVP implementation and proposed production deployment for the WA Energy AI Assistant.</div>
    </div>
    """, unsafe_allow_html=True)

    # --- MVP Stats ---
    st.markdown('<div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#6B7280;margin-bottom:8px;">Current MVP Metrics</div>', unsafe_allow_html=True)

    mvp_chunks = collection.count() if collection else 0
    mvp_docs = len(get_document_stats(collection)) if collection else 0
    mvp_pages = sum(s["pages"] for s in get_document_stats(collection).values()) if collection else 0

    st.markdown(f"""
    <div style="display:grid;grid-template-columns:repeat(5,1fr);gap:10px;margin-bottom:2rem;">
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:16px;text-align:center;">
            <div style="font-size:1.6rem;font-weight:700;color:#2E86AB;">{mvp_docs}</div>
            <div style="font-size:0.72rem;color:#6B7280;font-weight:600;">Documents</div>
        </div>
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:16px;text-align:center;">
            <div style="font-size:1.6rem;font-weight:700;color:#2E86AB;">{mvp_pages:,}</div>
            <div style="font-size:0.72rem;color:#6B7280;font-weight:600;">Pages Indexed</div>
        </div>
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:16px;text-align:center;">
            <div style="font-size:1.6rem;font-weight:700;color:#2E86AB;">{mvp_chunks:,}</div>
            <div style="font-size:0.72rem;color:#6B7280;font-weight:600;">Vector Chunks</div>
        </div>
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:16px;text-align:center;">
            <div style="font-size:1.6rem;font-weight:700;color:#2E86AB;">5</div>
            <div style="font-size:0.72rem;color:#6B7280;font-weight:600;">Data Sources</div>
        </div>
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:16px;text-align:center;">
            <div style="font-size:1.6rem;font-weight:700;color:#2E86AB;">4</div>
            <div style="font-size:0.72rem;color:#6B7280;font-weight:600;">AI Workflows</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- Current Architecture Diagram ---
    st.markdown('<div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#6B7280;margin-bottom:10px;">Current MVP Architecture</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="background:#FAFBFC;border:1px solid #E2E8F0;border-radius:14px;padding:2rem;margin-bottom:2rem;">
        <div style="text-align:center;margin-bottom:8px;">
            <span style="font-size:0.68rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#94A3B8;">Data Sources</span>
        </div>
        <div style="display:flex;justify-content:center;gap:12px;margin-bottom:16px;flex-wrap:wrap;">
            <div style="background:rgba(0,114,206,0.08);border:1px solid rgba(0,114,206,0.2);border-radius:8px;padding:8px 16px;text-align:center;">
                <div style="font-size:0.85rem;font-weight:600;color:#0072CE;">AEMO</div>
                <div style="font-size:0.68rem;color:#6B7280;">15 docs</div>
            </div>
            <div style="background:rgba(0,132,61,0.08);border:1px solid rgba(0,132,61,0.2);border-radius:8px;padding:8px 16px;text-align:center;">
                <div style="font-size:0.85rem;font-weight:600;color:#00843D;">WA Gov</div>
                <div style="font-size:0.68rem;color:#6B7280;">3 docs</div>
            </div>
            <div style="background:rgba(107,45,139,0.08);border:1px solid rgba(107,45,139,0.2);border-radius:8px;padding:8px 16px;text-align:center;">
                <div style="font-size:0.85rem;font-weight:600;color:#6B2D8B;">ERA WA</div>
                <div style="font-size:0.68rem;color:#6B7280;">3 docs</div>
            </div>
            <div style="background:rgba(120,190,32,0.08);border:1px solid rgba(120,190,32,0.2);border-radius:8px;padding:8px 16px;text-align:center;">
                <div style="font-size:0.85rem;font-weight:600;color:#78BE20;">CEC</div>
                <div style="font-size:0.68rem;color:#6B7280;">4 docs</div>
            </div>
        </div>
        <div style="text-align:center;color:#CBD5E1;font-size:1.2rem;margin:4px 0;">&#9660;</div>
        <div style="text-align:center;margin-bottom:12px;">
            <span style="font-size:0.72rem;background:#EEF2F7;padding:3px 12px;border-radius:10px;color:#64748B;font-weight:600;">PDF Download and Extraction (PyMuPDF)</span>
        </div>
        <div style="text-align:center;color:#CBD5E1;font-size:1.2rem;margin:4px 0;">&#9660;</div>
        <div style="display:flex;justify-content:center;gap:10px;margin:12px 0;flex-wrap:wrap;">
            <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:14px 20px;text-align:center;min-width:140px;">
                <div style="font-size:0.68rem;color:#94A3B8;font-weight:600;text-transform:uppercase;">Chunking</div>
                <div style="font-size:0.88rem;font-weight:600;color:#334155;">LangChain</div>
                <div style="font-size:0.72rem;color:#6B7280;">1000 chars / 200 overlap</div>
            </div>
            <div style="display:flex;align-items:center;color:#CBD5E1;font-size:1rem;">&#8594;</div>
            <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:14px 20px;text-align:center;min-width:140px;">
                <div style="font-size:0.68rem;color:#94A3B8;font-weight:600;text-transform:uppercase;">Embeddings</div>
                <div style="font-size:0.88rem;font-weight:600;color:#334155;">all-MiniLM-L6-v2</div>
                <div style="font-size:0.72rem;color:#6B7280;">384 dimensions</div>
            </div>
            <div style="display:flex;align-items:center;color:#CBD5E1;font-size:1rem;">&#8594;</div>
            <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:14px 20px;text-align:center;min-width:140px;">
                <div style="font-size:0.68rem;color:#94A3B8;font-weight:600;text-transform:uppercase;">Vector Store</div>
                <div style="font-size:0.88rem;font-weight:600;color:#334155;">ChromaDB</div>
                <div style="font-size:0.72rem;color:#6B7280;">Cosine similarity / HNSW</div>
            </div>
        </div>
        <div style="text-align:center;color:#CBD5E1;font-size:1.2rem;margin:8px 0;">&#9660;</div>
        <div style="background:linear-gradient(135deg,#0F2B46,#1A4D6E);border-radius:12px;padding:20px;margin:8px 0;">
            <div style="text-align:center;margin-bottom:12px;">
                <span style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#A8DAEF;">Application Layer</span>
            </div>
            <div style="display:flex;justify-content:center;gap:10px;flex-wrap:wrap;">
                <div style="background:rgba(255,255,255,0.1);border:1px solid rgba(255,255,255,0.15);border-radius:8px;padding:10px 16px;text-align:center;">
                    <div style="font-size:0.82rem;font-weight:600;color:white;">Streamlit UI</div>
                    <div style="font-size:0.68rem;color:#A8DAEF;">Chat + 3 Workflows</div>
                </div>
                <div style="background:rgba(255,255,255,0.1);border:1px solid rgba(255,255,255,0.15);border-radius:8px;padding:10px 16px;text-align:center;">
                    <div style="font-size:0.82rem;font-weight:600;color:white;">RAG Engine</div>
                    <div style="font-size:0.68rem;color:#A8DAEF;">Multi-query retrieval</div>
                </div>
                <div style="background:rgba(255,255,255,0.1);border:1px solid rgba(255,255,255,0.15);border-radius:8px;padding:10px 16px;text-align:center;">
                    <div style="font-size:0.82rem;font-weight:600;color:white;">Claude Sonnet 4.5</div>
                    <div style="font-size:0.68rem;color:#A8DAEF;">Structured JSON output</div>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- Tech Stack ---
    st.markdown('<div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#6B7280;margin-bottom:10px;">Tech Stack</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:2rem;">
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:16px;">
            <div style="font-weight:700;font-size:0.88rem;color:#1A4D6E;margin-bottom:10px;">Frontend & Hosting</div>
            <div style="display:flex;flex-direction:column;gap:6px;">
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;">
                    <span style="color:#334155;font-weight:500;">Streamlit</span>
                    <span style="color:#94A3B8;">UI Framework</span>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;">
                    <span style="color:#334155;font-weight:500;">Streamlit Cloud</span>
                    <span style="color:#94A3B8;">Deployment (free tier)</span>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;">
                    <span style="color:#334155;font-weight:500;">GitHub</span>
                    <span style="color:#94A3B8;">Source control + CI/CD</span>
                </div>
            </div>
        </div>
        <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:10px;padding:16px;">
            <div style="font-weight:700;font-size:0.88rem;color:#1A4D6E;margin-bottom:10px;">AI & Data</div>
            <div style="display:flex;flex-direction:column;gap:6px;">
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;">
                    <span style="color:#334155;font-weight:500;">Claude Sonnet 4.5</span>
                    <span style="color:#94A3B8;">LLM (Anthropic API)</span>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;">
                    <span style="color:#334155;font-weight:500;">ChromaDB</span>
                    <span style="color:#94A3B8;">Vector database</span>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;">
                    <span style="color:#334155;font-weight:500;">LangChain</span>
                    <span style="color:#94A3B8;">Document processing</span>
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;">
                    <span style="color:#334155;font-weight:500;">all-MiniLM-L6-v2</span>
                    <span style="color:#94A3B8;">Embeddings (384d)</span>
                </div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- RAG Pipeline Detail ---
    st.markdown('<div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#6B7280;margin-bottom:10px;">RAG Retrieval Strategies</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;margin-bottom:2rem;">
        <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:16px;">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
                <span style="font-size:1.1rem;">💬</span>
                <span style="font-weight:700;font-size:0.88rem;color:#334155;">Chat Q&A</span>
            </div>
            <div style="font-size:0.82rem;color:#64748B;line-height:1.5;">
                Single semantic query → Top 8 chunks → Claude generates conversational answer with source citations.
            </div>
        </div>
        <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:16px;">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
                <span style="font-size:1.1rem;">🔍</span>
                <span style="font-weight:700;font-size:0.88rem;color:#334155;">Compliance Checker</span>
            </div>
            <div style="font-size:0.82rem;color:#64748B;line-height:1.5;">
                5 targeted queries (registration, technical, capacity, compliance, security) → Merged top 15 chunks → Structured JSON assessment.
            </div>
        </div>
        <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:16px;">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
                <span style="font-size:1.1rem;">📊</span>
                <span style="font-weight:700;font-size:0.88rem;color:#334155;">Policy Briefing</span>
            </div>
            <div style="font-size:0.82rem;color:#64748B;line-height:1.5;">
                3 expanded queries (topic, policy framework, implementation status) → Depth-scaled results (8-18 chunks) → Executive brief JSON.
            </div>
        </div>
        <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:16px;">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:8px;">
                <span style="font-size:1.1rem;">⚖️</span>
                <span style="font-weight:700;font-size:0.88rem;color:#334155;">Gap Finder</span>
            </div>
            <div style="font-size:0.82rem;color:#64748B;line-height:1.5;">
                Broad query (top 30) → Post-retrieval partitioning by source category → Source-grouped context → Cross-reference analysis JSON.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- Proposed Production Architecture ---
    st.markdown('<div style="margin-top:1rem;margin-bottom:2rem;"><div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#6B7280;margin-bottom:10px;">Proposed Production Architecture</div></div>', unsafe_allow_html=True)

    st.markdown("""<div style="background:#FAFBFC;border:1px solid #E2E8F0;border-radius:14px;padding:2rem;margin-bottom:2rem;">
        <div style="display:grid;grid-template-columns:1fr auto 1fr auto 1fr;gap:0;align-items:start;">
            <div>
                <div style="text-align:center;margin-bottom:12px;">
                    <span style="font-size:0.68rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#94A3B8;">Users</span>
                </div>
                <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:14px;margin-bottom:8px;text-align:center;">
                    <div style="font-size:1.2rem;">👤</div>
                    <div style="font-size:0.82rem;font-weight:600;color:#334155;">Internal Analysts</div>
                    <div style="font-size:0.7rem;color:#94A3B8;">SSO / Azure AD</div>
                </div>
                <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:14px;text-align:center;">
                    <div style="font-size:1.2rem;">🏢</div>
                    <div style="font-size:0.82rem;font-weight:600;color:#334155;">Stakeholders</div>
                    <div style="font-size:0.7rem;color:#94A3B8;">Role-based access</div>
                </div>
            </div>
            <div style="display:flex;align-items:center;padding:0 12px;color:#CBD5E1;font-size:1.2rem;margin-top:60px;">&#8594;</div>
            <div>
                <div style="text-align:center;margin-bottom:12px;">
                    <span style="font-size:0.68rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#94A3B8;">Application Tier</span>
                </div>
                <div style="background:linear-gradient(135deg,#0F2B46,#1A4D6E);border-radius:10px;padding:14px;margin-bottom:8px;">
                    <div style="font-size:0.82rem;font-weight:600;color:white;">Frontend</div>
                    <div style="font-size:0.7rem;color:#A8DAEF;">React / Next.js or Streamlit Enterprise</div>
                    <div style="font-size:0.7rem;color:#A8DAEF;">Azure App Service / AWS ECS</div>
                </div>
                <div style="background:linear-gradient(135deg,#0F2B46,#1A4D6E);border-radius:10px;padding:14px;margin-bottom:8px;">
                    <div style="font-size:0.82rem;font-weight:600;color:white;">API Layer</div>
                    <div style="font-size:0.7rem;color:#A8DAEF;">FastAPI + LangChain</div>
                    <div style="font-size:0.7rem;color:#A8DAEF;">Rate limiting, logging, audit trail</div>
                </div>
                <div style="background:linear-gradient(135deg,#0F2B46,#1A4D6E);border-radius:10px;padding:14px;">
                    <div style="font-size:0.82rem;font-weight:600;color:white;">LLM Gateway</div>
                    <div style="font-size:0.7rem;color:#A8DAEF;">Anthropic Claude API</div>
                    <div style="font-size:0.7rem;color:#A8DAEF;">Prompt management + guardrails</div>
                </div>
            </div>
            <div style="display:flex;align-items:center;padding:0 12px;color:#CBD5E1;font-size:1.2rem;margin-top:60px;">&#8594;</div>
            <div>
                <div style="text-align:center;margin-bottom:12px;">
                    <span style="font-size:0.68rem;font-weight:700;text-transform:uppercase;letter-spacing:0.06em;color:#94A3B8;">Data Tier</span>
                </div>
                <div style="background:rgba(16,185,129,0.08);border:1px solid rgba(16,185,129,0.19);border-radius:10px;padding:14px;margin-bottom:8px;">
                    <div style="font-size:0.82rem;font-weight:600;color:#065F46;">Vector DB (Managed)</div>
                    <div style="font-size:0.7rem;color:#6B7280;">Pinecone / Weaviate / pgvector</div>
                    <div style="font-size:0.7rem;color:#6B7280;">Persistent, scalable, managed</div>
                </div>
                <div style="background:rgba(59,130,246,0.08);border:1px solid rgba(59,130,246,0.19);border-radius:10px;padding:14px;margin-bottom:8px;">
                    <div style="font-size:0.82rem;font-weight:600;color:#1E40AF;">Document Store</div>
                    <div style="font-size:0.7rem;color:#6B7280;">Azure Blob / S3</div>
                    <div style="font-size:0.7rem;color:#6B7280;">Automated ingestion pipeline</div>
                </div>
                <div style="background:rgba(245,158,11,0.08);border:1px solid rgba(245,158,11,0.19);border-radius:10px;padding:14px;">
                    <div style="font-size:0.82rem;font-weight:600;color:#92400E;">Audit & Analytics</div>
                    <div style="font-size:0.7rem;color:#6B7280;">PostgreSQL + logging</div>
                    <div style="font-size:0.7rem;color:#6B7280;">Usage tracking, compliance logs</div>
                </div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    # --- MVP vs Production Comparison ---
    st.markdown('<div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#6B7280;margin-bottom:10px;">MVP → Production Roadmap</div>', unsafe_allow_html=True)

    st.markdown("""<div style="display:grid;grid-template-columns:1fr 1fr;gap:0;margin-bottom:2rem;border:1px solid #E2E8F0;border-radius:12px;overflow:hidden;">
        <div style="background:#F8FAFC;padding:20px;">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                <span style="background:#2E86AB;color:white;padding:3px 10px;border-radius:10px;font-size:0.72rem;font-weight:700;">CURRENT MVP</span>
            </div>
            <div style="display:flex;flex-direction:column;gap:10px;">
                <div style="display:flex;gap:8px;align-items:start;">
                    <span style="color:#2E86AB;font-size:0.9rem;flex-shrink:0;">&#9679;</span>
                    <div><div style="font-size:0.85rem;font-weight:600;color:#334155;">Streamlit Cloud</div><div style="font-size:0.75rem;color:#6B7280;">Free tier, public URL</div></div>
                </div>
                <div style="display:flex;gap:8px;align-items:start;">
                    <span style="color:#2E86AB;font-size:0.9rem;flex-shrink:0;">&#9679;</span>
                    <div><div style="font-size:0.85rem;font-weight:600;color:#334155;">ChromaDB (embedded)</div><div style="font-size:0.75rem;color:#6B7280;">Rebuilt on deploy from PDFs</div></div>
                </div>
                <div style="display:flex;gap:8px;align-items:start;">
                    <span style="color:#2E86AB;font-size:0.9rem;flex-shrink:0;">&#9679;</span>
                    <div><div style="font-size:0.85rem;font-weight:600;color:#334155;">25 curated PDFs</div><div style="font-size:0.75rem;color:#6B7280;">Static document set</div></div>
                </div>
                <div style="display:flex;gap:8px;align-items:start;">
                    <span style="color:#2E86AB;font-size:0.9rem;flex-shrink:0;">&#9679;</span>
                    <div><div style="font-size:0.85rem;font-weight:600;color:#334155;">Single API key</div><div style="font-size:0.75rem;color:#6B7280;">No auth, no audit</div></div>
                </div>
            </div>
        </div>
        <div style="background:white;padding:20px;">
            <div style="display:flex;align-items:center;gap:8px;margin-bottom:14px;">
                <span style="background:#10B981;color:white;padding:3px 10px;border-radius:10px;font-size:0.72rem;font-weight:700;">PRODUCTION</span>
            </div>
            <div style="display:flex;flex-direction:column;gap:10px;">
                <div style="display:flex;gap:8px;align-items:start;">
                    <span style="color:#10B981;font-size:0.9rem;flex-shrink:0;">&#9679;</span>
                    <div><div style="font-size:0.85rem;font-weight:600;color:#334155;">Cloud-hosted (Azure/AWS)</div><div style="font-size:0.75rem;color:#6B7280;">SSO, RBAC, enterprise SLA</div></div>
                </div>
                <div style="display:flex;gap:8px;align-items:start;">
                    <span style="color:#10B981;font-size:0.9rem;flex-shrink:0;">&#9679;</span>
                    <div><div style="font-size:0.85rem;font-weight:600;color:#334155;">Managed Vector DB</div><div style="font-size:0.75rem;color:#6B7280;">Pinecone / pgvector &#8212; persistent, scalable</div></div>
                </div>
                <div style="display:flex;gap:8px;align-items:start;">
                    <span style="color:#10B981;font-size:0.9rem;flex-shrink:0;">&#9679;</span>
                    <div><div style="font-size:0.85rem;font-weight:600;color:#334155;">Automated ingestion</div><div style="font-size:0.75rem;color:#6B7280;">Watch for new AEMO/ERA docs, auto-index</div></div>
                </div>
                <div style="display:flex;gap:8px;align-items:start;">
                    <span style="color:#10B981;font-size:0.9rem;flex-shrink:0;">&#9679;</span>
                    <div><div style="font-size:0.85rem;font-weight:600;color:#334155;">Full audit trail</div><div style="font-size:0.75rem;color:#6B7280;">Query logging, compliance, usage analytics</div></div>
                </div>
                <div style="display:flex;gap:8px;align-items:start;">
                    <span style="color:#10B981;font-size:0.9rem;flex-shrink:0;">&#9679;</span>
                    <div><div style="font-size:0.85rem;font-weight:600;color:#334155;">API layer + guardrails</div><div style="font-size:0.75rem;color:#6B7280;">Rate limits, prompt injection defence, cost control</div></div>
                </div>
            </div>
        </div>
    </div>""", unsafe_allow_html=True)

    # --- Expansion Opportunities ---
    st.markdown('<div style="font-size:0.72rem;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:#6B7280;margin-bottom:10px;">Expansion Opportunities</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:12px;margin-bottom:2rem;">
        <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:16px;border-top:3px solid #2E86AB;">
            <div style="font-size:1.1rem;margin-bottom:6px;">📡</div>
            <div style="font-weight:700;font-size:0.88rem;color:#334155;margin-bottom:4px;">Live Data Integration</div>
            <div style="font-size:0.8rem;color:#64748B;line-height:1.5;">
                Connect to AEMO's real-time dispatch and pricing APIs. Enable questions like "What was yesterday's peak demand?"
            </div>
        </div>
        <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:16px;border-top:3px solid #6B2D8B;">
            <div style="font-size:1.1rem;margin-bottom:6px;">🔄</div>
            <div style="font-weight:700;font-size:0.88rem;color:#334155;margin-bottom:4px;">Multi-Jurisdiction</div>
            <div style="font-size:0.8rem;color:#64748B;line-height:1.5;">
                Expand to NEM (east coast) regulations. Compare WA WEM rules with NEM equivalents for national operators.
            </div>
        </div>
        <div style="background:white;border:1px solid #E2E8F0;border-radius:10px;padding:16px;border-top:3px solid #10B981;">
            <div style="font-size:1.1rem;margin-bottom:6px;">📝</div>
            <div style="font-weight:700;font-size:0.88rem;color:#334155;margin-bottom:4px;">Report Generation</div>
            <div style="font-size:0.8rem;color:#64748B;line-height:1.5;">
                Export compliance reports and policy briefings as branded PDF/Word documents for internal distribution.
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # --- Footer ---
    st.markdown("""
    <div style="text-align:center;padding:1.5rem 0;border-top:1px solid #E2E8F0;margin-top:1rem;font-size:0.8rem;color:#94A3B8;">
        Built with <strong style="color:#64748B;">Claude Sonnet 4.5</strong> ·
        <strong style="color:#64748B;">LangChain</strong> ·
        <strong style="color:#64748B;">ChromaDB</strong> ·
        <strong style="color:#64748B;">Streamlit</strong>
        <br>Data sourced from AEMO, Energy Policy WA, ERA WA, Clean Energy Council
    </div>
    """, unsafe_allow_html=True)
