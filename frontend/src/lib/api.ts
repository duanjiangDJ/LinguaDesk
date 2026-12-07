import type {
  GlossaryEntry,
  HealthInfo,
  HotwordEntry,
  RevisionRecord,
  Segment,
  Session,
  Speaker,
} from './types';

async function req<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const body = await res.text().catch(() => '');
    throw new Error(`HTTP ${res.status}: ${body || res.statusText}`);
  }
  return res.json() as Promise<T>;
}

export const api = {
  health: () => req<HealthInfo>('/api/health'),
  listSessions: () => req<Session[]>('/api/sessions'),
  createSession: (title?: string, max_speakers = 8) =>
    req<Session>('/api/sessions', {
      method: 'POST',
      body: JSON.stringify({ title: title || `会议 ${new Date().toLocaleTimeString()}`, max_speakers }),
    }),
  getSession: (id: string) =>
    req<{ session: Session; speakers: Speaker[]; segments: Segment[] }>(`/api/sessions/${id}`),
  deleteSession: (id: string) =>
    req<{ deleted: boolean; session_id: string }>(`/api/sessions/${id}`, { method: 'DELETE' }),
  getSessionExportUrl: (sessionId: string, format: 'srt' | 'csv' | 'jsonl') =>
    `/api/sessions/${encodeURIComponent(sessionId)}/export?format=${format}`,
  uploadAudio: async (sessionId: string, file: File) => {
    const form = new FormData();
    form.append('file', file);
    const res = await fetch(`/api/sessions/${sessionId}/audio-file`, { method: 'POST', body: form });
    if (!res.ok) throw new Error(`上传失败: HTTP ${res.status}`);
    return res.json();
  },
  editSegment: (
    sessionId: string,
    segmentId: string,
    payload: {
      source_text?: string;
      translated_text?: string;
      speaker_id?: string;
      confirm?: boolean;
    }
  ) =>
    req<{ segment: Segment; retranslated_spans?: number[]; total_spans?: number; revision?: RevisionRecord }>(
      `/api/sessions/${sessionId}/segments/${segmentId}`,
      { method: 'PATCH', body: JSON.stringify(payload) }
    ),
  resolveCandidate: (sessionId: string, segmentId: string, action: 'accept' | 'reject') =>
    req<Segment>(`/api/sessions/${sessionId}/segments/${segmentId}/candidate`, {
      method: 'POST',
      body: JSON.stringify({ action }),
    }),
  deleteSegment: (sessionId: string, segmentId: string) =>
    req<{ deleted: boolean; segment_id: string; speaker_updates?: Speaker[] }>(
      `/api/sessions/${sessionId}/segments/${segmentId}`,
      { method: 'DELETE' }
    ),
  mergeSegmentUp: (sessionId: string, segmentId: string) =>
    req<{ segment: Segment; removed_segment_id: string; speaker_updates?: Speaker[] }>(
      `/api/sessions/${sessionId}/segments/${segmentId}/merge-up`,
      { method: 'POST' }
    ),
  renameSpeaker: (sessionId: string, speakerId: string, display_name: string) =>
    req<Speaker>(`/api/sessions/${sessionId}/speakers/${speakerId}/rename`, {
      method: 'POST',
      body: JSON.stringify({ display_name }),
    }),
  confirmSpeaker: (sessionId: string, speakerId: string) =>
    req<Speaker>(`/api/sessions/${sessionId}/speakers/${speakerId}/confirm`, {
      method: 'POST',
    }),
  deleteSpeaker: (sessionId: string, speakerId: string) =>
    req<{ deleted: boolean; speaker_id: string; removed_segment_ids: string[] }>(
      `/api/sessions/${sessionId}/speakers/${speakerId}`,
      { method: 'DELETE' }
    ),
  listHotwords: () => req<HotwordEntry[]>('/api/knowledge/hotwords'),
  addHotword: (phrase: string, lang = 'auto', boost = 2.0) =>
    req<HotwordEntry>('/api/knowledge/hotwords', {
      method: 'POST',
      body: JSON.stringify({ phrase, lang, boost }),
    }),
  deleteHotword: (id: string) => req<{ deleted: boolean }>(`/api/knowledge/hotwords/${id}`, { method: 'DELETE' }),
  listGlossary: () => req<GlossaryEntry[]>('/api/knowledge/glossary'),
  addGlossary: (source_term: string, target_term: string, source_lang = 'zh', target_lang = 'en') =>
    req<GlossaryEntry>('/api/knowledge/glossary', {
      method: 'POST',
      body: JSON.stringify({ source_term, target_term, source_lang, target_lang, case_sensitive: false }),
    }),
  deleteGlossary: (id: string) => req<{ deleted: boolean }>(`/api/knowledge/glossary/${id}`, { method: 'DELETE' }),
  listRevisions: (sessionId?: string) =>
    req<RevisionRecord[]>(sessionId ? `/api/revisions?session_id=${encodeURIComponent(sessionId)}` : '/api/revisions'),
  listLoopbackDevices: () =>
    req<{
      supported: boolean;
      devices: Array<{ index: number; name: string; sample_rate: number; channels: number; is_default: boolean }>;
    }>('/api/audio/loopback/devices'),
  startLoopback: (sessionId: string, device_index?: number) =>
    req<{ active: boolean; device_name: string }>(`/api/sessions/${sessionId}/loopback/start`, {
      method: 'POST',
      body: JSON.stringify(device_index !== undefined ? { device_index } : {}),
    }),
  stopLoopback: (sessionId: string) =>
    req<{ active: boolean }>(`/api/sessions/${sessionId}/loopback/stop`, { method: 'POST' }),
};

export function createSessionWsUrl(sessionId: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}/ws/sessions/${sessionId}`;
}
