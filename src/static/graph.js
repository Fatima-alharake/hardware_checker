/** Interactive vis-network graph controller (static layout, no live physics). */
const NODE_STYLES = {
  Conflict:    { color: { background: '#AA6A6A', border: '#824949' }, size: 20, borderWidth: 3 },
  Requirement: { color: { background: '#793C5B', border: '#5A2942' }, size: 15, borderWidth: 2 },
  Replaced:    { color: { background: '#9E95A0', border: '#7A707C' }, size: 13, borderWidth: 2, fontColor: '#7A707C' },
  Stakeholder: { color: { background: '#727E6A', border: '#54604D' }, size: 15, borderWidth: 2 },
  Source:      { color: { background: '#CFB4A3', border: '#A68875' }, size: 15, borderWidth: 2 },
  Subsystem:   { color: { background: '#38303B', border: '#211B24' }, size: 18, borderWidth: 2 },
};

const EDGE_STYLES = {
  CONFLICTS_WITH: { label: 'CONFLICTS_WITH', color: '#AA6A6A', width: 3, dashes: false },
  REPLACES:       { label: 'REPLACES',       color: '#793C5B', width: 2, dashes: true },
  DEFAULT:        { label: '',               color: '#CFB4A3', width: 1.5, dashes: false },
};

window.GraphView = class GraphView {
  constructor(container, { onSelectNode }) {
    this.nodesDS = new vis.DataSet([]);
    this.edgesDS = new vis.DataSet([]);
    this.network = new vis.Network(container, { nodes: this.nodesDS, edges: this.edgesDS }, {
      physics: {
        enabled: false,
        stabilization: { enabled: true, iterations: 150, fit: true },
        barnesHut: { gravitationalConstant: -4200, centralGravity: 0.28, springLength: 145, damping: 0.14 },
      },
      interaction: { hover: true, zoomSpeed: 0.8 },
    });
    this.network.on('click', p => onSelectNode(p.nodes[0] || null));
  }

  render(rawNodes, rawEdges, showSubsystems) {
    const visNodes = rawNodes.map(n => {
      const kind = n.label === 'Requirement' && (n.status === 'Conflict' || n.status === 'Replaced')
        ? n.status
        : n.label;
      const st = NODE_STYLES[kind] || NODE_STYLES.Subsystem;
      return {
        id: n.key,
        label: n.id || n.name || n.title || n.key,
        shape: 'dot',
        size: st.size,
        color: st.color,
        borderWidth: st.borderWidth,
        hidden: !showSubsystems && n.label === 'Subsystem',
        font: { color: st.fontColor || '#38303B', size: 12, face: 'Inter, system-ui, sans-serif' },
      };
    });

    const visEdges = rawEdges.map((e, i) => {
      const st = EDGE_STYLES[e.type] || EDGE_STYLES.DEFAULT;
      return {
        id: `${e.source}__${e.type}__${e.target}__${i}`,
        from: e.source,
        to: e.target,
        arrows: 'to',
        ...st,
        font: { color: st.color, size: 9.5, align: 'middle', strokeWidth: 3, strokeColor: '#FFFFFF' },
      };
    });

    this.nodesDS.clear();
    this.edgesDS.clear();
    this.nodesDS.add(visNodes);
    this.edgesDS.add(visEdges);

    if (visNodes.length > 0) {
      this.network.setOptions({ physics: { enabled: true } });
      this.network.once('stabilizationIterationsDone', () => {
        this.network.setOptions({ physics: { enabled: false } });
        this.network.fit({ animation: false });
      });
      this.network.stabilize(150);
    }
  }

  fit() { this.network.fit({ animation: { duration: 250 } }); }
  zoom(factor) { this.network.moveTo({ scale: this.network.getScale() * factor, animation: { duration: 180 } }); }
  focus(key) { this.network.selectNodes([key]); this.network.focus(key, { scale: 1.2, animation: { duration: 260 } }); }

  setSubsystemsVisible(rawNodes, visible) {
    rawNodes
      .filter(n => n.label === 'Subsystem')
      .forEach(n => this.nodesDS.update({ id: n.key, hidden: !visible }));
  }
};
