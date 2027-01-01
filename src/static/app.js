/** Alpine.js workbench state and UI actions for Hardware_Checker. */
const BADGE_CLASSES = {
  Conflict:    'bg-rosewood/15 text-rosewood',
  Replaced:    'bg-eggplant/10 text-eggplant/60',
  Requirement: 'bg-plum/15 text-plum',
  Stakeholder: 'bg-sage/20 text-sage',
  Source:      'bg-blush/35 text-eggplant',
  Subsystem:   'bg-eggplant/12 text-eggplant',
};

const REQ_SORT_ORDER = { Conflict: 0, Active: 1, Replaced: 2 };

window.workbench = function workbench() {
  let graphView = null;

  return {
    tab: 'docs',
    showSubsystems: true,
    dragging: false,
    uploading: false,
    uploadStatus: '',
    loadingGraph: false,
    busyAction: false,

    legend: [
      { label: 'Conflict',    dot: 'bg-rosewood' },
      { label: 'Requirement', dot: 'bg-plum' },
      { label: 'Replaced',    dot: 'bg-[#9E95A0]' },
      { label: 'Stakeholder', dot: 'bg-sage' },
      { label: 'Source',      dot: 'bg-blush border border-eggplant/25' },
      { label: 'Subsystem',   dot: 'bg-eggplant' },
    ],

    health: { status: '', backend: '', fallback_error: null, gemini_configured: false, gemini_model: '' },
    summary: { nodes: 0, edges: 0, requirements: 0, active_requirements: 0, sources: 0, stakeholders: 0, subsystems: 0, conflicts: 0 },
    rawNodes: [],
    rawEdges: [],
    conflicts: [],
    selectedNode: null,
    selectedDocTitle: '',
    lastIngestion: null,
    banner: { type: 'info', text: '' },
    chatInput: '',
    chatSending: false,
    chatMessages: [],
    starterPrompts: [
      'Summarize all active conflicts',
      'List active requirements by subsystem',
    ],

    get sources() {
      return this.rawNodes.filter(n => n.label === 'Source').sort((a, b) => (a.title || '').localeCompare(b.title || ''));
    },
    get selectedDoc() {
      return this.sources.find(s => s.title === this.selectedDocTitle) || null;
    },
    get requirements() {
      return this.rawNodes
        .filter(n => n.label === 'Requirement')
        .sort((a, b) => ((REQ_SORT_ORDER[a.status] ?? 1) - (REQ_SORT_ORDER[b.status] ?? 1)) || (a.id || '').localeCompare(b.id || ''));
    },
    get tabs() {
      return [
        { id: 'docs',         label: 'Documents',    count: this.summary.sources,      cls: 'bg-blush/30 text-eggplant' },
        { id: 'conflicts',    label: 'Conflicts',    count: this.summary.conflicts,    cls: this.summary.conflicts ? 'bg-rosewood/15 text-rosewood font-bold' : 'bg-sage/20 text-sage font-bold' },
        { id: 'requirements', label: 'Requirements', count: this.summary.requirements, cls: 'bg-blush/30 text-eggplant' },
        { id: 'chat',         label: 'Chat',         count: this.chatMessages.length,  cls: 'bg-plum/15 text-plum' },
      ];
    },

    async init() {
      graphView = new window.GraphView(document.getElementById('graphCanvas'), {
        onSelectNode: key => { this.selectedNode = key ? this.rawNodes.find(n => n.key === key) || null : null; },
      });
      await this.refreshAll();
    },

    async refreshAll() {
      this.loadingGraph = true;
      try {
        const [health, data] = await Promise.all([window.HardwareApi.getHealth(), window.HardwareApi.getGraph()]);
        this.health = health;
        this.rawNodes = data.nodes || [];
        this.rawEdges = data.edges || [];
        this.conflicts = data.conflicts || [];
        this.summary = data.summary || this.summary;

        if (!this.sources.some(s => s.title === this.selectedDocTitle)) {
          this.selectedDocTitle = this.sources[0]?.title || '';
        }
        if (this.selectedNode) {
          this.selectedNode = this.rawNodes.find(n => n.key === this.selectedNode.key) || null;
        }
        graphView?.render(this.rawNodes, this.rawEdges, this.showSubsystems);
      } catch (err) {
        this.banner = { type: 'error', text: err.message || 'Could not reach backend API.' };
      } finally {
        this.loadingGraph = false;
      }
    },

    async runAction(fn, successMsg, type = 'success') {
      this.busyAction = true;
      try {
        await fn();
        await this.refreshAll();
        this.banner = { type, text: successMsg };
      } catch (err) {
        this.banner = { type: 'error', text: err.message || 'Action failed.' };
      } finally {
        this.busyAction = false;
      }
    },

    async handleFiles(fileList) {
      const files = Array.from(fileList || []);
      if (!files.length || this.uploading) return;
      this.uploading = true;
      this.banner.text = '';
      let count = 0;

      try {
        for (const [i, file] of files.entries()) {
          this.uploadStatus = `Ingesting ${file.name} (${i + 1}/${files.length})…`;
          const res = await window.HardwareApi.ingestFile(file);
          this.lastIngestion = res;
          this.selectedDocTitle = res.source_title;
          count++;
        }
        await this.refreshAll();
        this.banner = { type: 'success', text: `Ingested ${count} document${count === 1 ? '' : 's'} into the graph.` };
      } catch (err) {
        await this.refreshAll();
        this.banner = { type: 'error', text: err.message || 'Document ingestion failed.' };
      } finally {
        this.uploading = false;
        this.uploadStatus = '';
      }
    },

    resolveConflict(reqA, reqB) {
      return this.runAction(() => window.HardwareApi.resolveConflict(reqA, reqB), `Resolved conflict between ${reqA} and ${reqB}.`);
    },

    deleteRequirement(reqId) {
      if (!confirm(`Delete requirement ${reqId} from the graph?`)) return;
      return this.runAction(async () => {
        await window.HardwareApi.deleteRequirement(reqId);
        this.selectedNode = null;
      }, `Deleted requirement ${reqId}.`);
    },

    clearGraph() {
      if (!confirm('Clear all nodes and edges from the knowledge graph?')) return;
      return this.runAction(async () => {
        await window.HardwareApi.clearGraph();
        this.selectedNode = null;
        this.lastIngestion = null;
        this.chatMessages = [];
      }, 'Knowledge graph cleared.', 'info');
    },

    async sendChat(preset) {
      const text = (preset ?? this.chatInput).trim();
      if (!text || this.chatSending) return;

      const history = this.chatMessages
        .filter(m => !m.isError)
        .map(m => ({ role: m.role, content: m.content }));
      this.chatMessages.push({ role: 'user', content: text });
      if (!preset) this.chatInput = '';
      this.chatSending = true;
      this.scrollChat();

      try {
        const res = await window.HardwareApi.queryAgent(text, history);
        this.chatMessages.push({
          role: 'assistant',
          content: res.answer || '(No response)',
          tool_calls: res.tool_calls || [],
          graph_mutated: Boolean(res.graph_mutated),
        });
        if (res.graph_mutated) {
          await this.refreshAll();
        }
      } catch (err) {
        this.chatMessages.push({
          role: 'assistant',
          content: `**Error:** ${err.message || 'Could not query agent.'}`,
          tool_calls: [],
          graph_mutated: false,
          isError: true,
        });
      } finally {
        this.chatSending = false;
        this.scrollChat();
      }
    },

    scrollChat() {
      this.$nextTick(() => {
        const el = this.$refs.chatScroll;
        if (el) el.scrollTop = el.scrollHeight;
      });
    },

    renderMarkdown(text) {
      const raw = window.marked ? window.marked.parse(text || '') : (text || '');
      return window.DOMPurify ? window.DOMPurify.sanitize(raw) : raw;
    },

    fitGraph() { graphView?.fit(); },
    zoom(f) { graphView?.zoom(f); },
    toggleSubsystems() {
      this.showSubsystems = !this.showSubsystems;
      graphView?.setSubsystemsVisible(this.rawNodes, this.showSubsystems);
    },
    focusNode(key) {
      const node = this.rawNodes.find(n => n.key === key);
      if (!node) return;
      if (node.label === 'Subsystem' && !this.showSubsystems) this.toggleSubsystems();
      this.selectedNode = node;
      graphView?.focus(key);
    },

    nodeDisplayName: n => n.id || n.name || n.title || n.key,
    nodeDescription(n) {
      if (n.label === 'Requirement') return n.statement || '';
      if (n.label === 'Stakeholder') return n.role || 'Stakeholder';
      if (n.label === 'Subsystem') return n.domain || 'Subsystem';
      return [n.type, n.date].filter(Boolean).join(' · ') || 'Source document';
    },
    nodeTag(n) {
      if (n.label !== 'Requirement') return n.label || 'Node';
      return n.status === 'Conflict' ? 'Conflict Detected' : `Requirement · ${n.status || 'Active'}`;
    },
    badgeClass(n) {
      const key = n.label === 'Requirement' && (n.status === 'Conflict' || n.status === 'Replaced') ? n.status : n.label;
      return BADGE_CLASSES[key] || BADGE_CLASSES.Subsystem;
    },
    relatedNodes(key) {
      return this.rawEdges
        .filter(e => e.source === key || e.target === key)
        .map(e => {
          const otherKey = e.source === key ? e.target : e.source;
          const other = this.rawNodes.find(n => n.key === otherKey);
          return { key: otherKey, type: e.type, label: other ? this.nodeDisplayName(other) : otherKey };
        });
    },
    nodeSnippet(n) {
      if (n.label === 'Source') return n.content || '';
      if (n.label !== 'Requirement') return '';
      const edge = this.rawEdges.find(e => e.source === n.key && e.type === 'EXTRACTED_FROM');
      return edge ? (this.rawNodes.find(x => x.key === edge.target)?.content || '') : '';
    },
  };
};
