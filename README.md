# Hardware Checker

Multi-Agent Knowledge Graph & Chatbot for Hardware Requirements Conflict Detection.

This repository is a clean rebuild of an earlier private prototype, created to maintain a clean commit history and incorporate the architectural, performance, and UX fixes learned from the first version.

## Project Overview

Hardware_Checker ingests engineering documents (`.pdf`, `.docx`, `.txt`, `.xml`) or ad-hoc text requirements, extracts structured requirements and stakeholders using an LLM + Hybrid GraphRAG pipeline, stores them in a Neo4j knowledge graph, and automatically detects physical, electrical, thermal, latency, security, and cost conflicts between requirements.

### Core features that will be implemented
- **Multi-Format Document Ingestion**: Parses `.pdf` (`pypdf`), `.docx` (`python-docx`), `.txt`, and `.xml` specs into source chunks and graph entities.
- **Hybrid GraphRAG & Citations**: Combines overlapping document chunking, BM25 + Gemini vector embeddings, and 1–2 hop graph expansion so answers cite exact `[Source · chunk N]` passages.
- **Interactive Conflict Graph**: Light-mode graph with edges and conflicting `(:Requirement)` nodes are highlighted in **RED**.
- **Interactive Tool-Calling Agent**: Query the graph with cited source evidence and exact budget math (`Query Mode`), add/update/delete requirements with automatic conflict re-checks (`Mutate Mode`), or dry-run candidate requirements before committing (`What-If Preview`).
- **Multi-Agent Design Review Board**: 3-node LangGraph workflow (`analyst → critics → synthesizer`) that produces subsystem critiques, trade-off options.
- **Conflict Resolution & Audit Export**: Propose engineering trade-offs, mark conflicts resolved, and export conflict audit reports to `.md` or `.pdf`.

---

## Lessons Learned & Fixes from the Previous Repo

Rebuilding from scratch addresses several bottlenecks and design issues discovered in the earlier prototype:

| Area | Issue in Previous Repo | Fix |
| :--- | :--- | :--- |
| **Neo4j Performance** | Repeated full-graph queries, heavy data transfers, and separate DB sessions per write. | Reused single graph snapshots, trimmed edge payloads, and batched writes per session. |
| **Frontend Bloat** | Graph iframe shipped hidden chunk/embedding data and re-rendered on every UI interaction. | Filtered hidden data out of the graph payload and cached graph & export renders. |
| **Startup Speed** | Heavy imports and blocking Neo4j/LLM connections slowed initial app load. | Lazy-loaded heavy libraries and moved backend connections to a background thread. |
| **LLM Accuracy** | Unreliable budget math and uncited answers. | Added a safe math tool and chunk-level source citations via Hybrid GraphRAG. |
| **UI & Scope** | Duplicate tabs, gamification clutter, hardcoded fallback rules, and stale state on reset. | Simplified to 3 tabs, removed gamification/hardcoded rules, and fixed full state resets. |
| **Dependencies** | Redundant PDF libraries and unused LLM providers. | Standardized on `pypdf` and Gemini only. |