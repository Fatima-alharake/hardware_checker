/** Thin HTTP client for the Hardware_Checker FastAPI backend. */
async function request(url, opts, fallbackError) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `${fallbackError} (${res.status})`);
  return data;
}

window.HardwareApi = {
  getHealth: () => request('/api/health', {}, 'Health check failed'),
  getGraph: () => request('/api/graph', {}, 'Failed to load graph'),
  clearGraph: () => request('/api/graph/clear', { method: 'POST' }, 'Failed to clear graph'),

  ingestFile(file) {
    const body = new FormData();
    body.append('file', file);
    return request('/api/ingest', { method: 'POST', body }, `Failed to ingest ${file.name}`);
  },

  resolveConflict: (req_a, req_b) =>
    request('/api/conflicts/resolve', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ req_a, req_b }),
    }, 'Failed to resolve conflict'),

  deleteRequirement: (reqId) =>
    request(`/api/requirements/${encodeURIComponent(reqId)}`, { method: 'DELETE' }, `Failed to delete ${reqId}`),

  queryAgent: (message, history = []) =>
    request('/api/query', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message, history }),
    }, 'Chat query failed'),
};
