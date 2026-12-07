import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  CheckCircle2,
  ChevronDown,
  Download,
  Loader2,
  Mic,
  MicOff,
  PanelRightClose,
  PanelRightOpen,
  Plus,
  Trash2,
  Upload,
} from 'lucide-react';
import { api, createSessionWsUrl } from './lib/api';
import { MicStreamer } from './lib/mic';
import type {
  GlossaryEntry,
  HealthInfo,
  HotwordEntry,
  RevisionRecord,
  Segment,
  Session,
  Speaker,
} from './lib/types';
import { type InspectorTab, RightPanel } from './components/RightPanel';
import { SegmentCard } from './components/SegmentCard';

export const App: React.FC = () => {
  const [health, setHealth] = useState<HealthInfo | null>(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [sessions, setSessions] = useState<Session[]>([]);
  const [activeSession, setActiveSession] = useState<Session | null>(null);
  const [speakers, setSpeakers] = useState<Speaker[]>([]);
  const [segments, setSegments] = useState<Segment[]>([]);
  const [selectedSpeakerId, setSelectedSpeakerId] = useState<string | null>(null);
  const [overflowWarning, setOverflowWarning] = useState<string | null>(null);

  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<InspectorTab>('speakers');

  const [hotwords, setHotwords] = useState<HotwordEntry[]>([]);
  const [glossary, setGlossary] = useState<GlossaryEntry[]>([]);
  const [revisions, setRevisions] = useState<RevisionRecord[]>([]);

  const [micActive, setMicActive] = useState(false);
  const [micLevel, setMicLevel] = useState(0);
  const [captureMode, setCaptureMode] = useState<'wasapi' | 'mic'>('wasapi');
  const [loopbackSupported, setLoopbackSupported] = useState(true);
  const [loopbackDeviceName, setLoopbackDeviceName] = useState('');

  const [exportMenuOpen, setExportMenuOpen] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [showScrollToBottom, setShowScrollToBottom] = useState(false);

  const wsRef = useRef<WebSocket | null>(null);
  const micRef = useRef<MicStreamer | null>(null);
  const micBusyRef = useRef(false);
  const lastLevelAtRef = useRef(0);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const exportMenuRef = useRef<HTMLDivElement | null>(null);

  const transcriptScrollRef = useRef<HTMLDivElement | null>(null);
  const transcriptContentRef = useRef<HTMLDivElement | null>(null);
  const autoScrollEnabledRef = useRef(true);
  const lastScrollTopRef = useRef(0);
  const programmaticScrollRef = useRef(false);
  const bootstrappedRef = useRef(false);
  const wasModelLoadingRef = useRef(false);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => setToast((cur) => (cur === msg ? null : cur)), 3000);
  }, []);

  const snapToBottom = useCallback((behavior: ScrollBehavior = 'auto') => {
    const el = transcriptScrollRef.current;
    if (!el) return;
    programmaticScrollRef.current = true;
    if (behavior === 'smooth') {
      el.scrollTo({ top: el.scrollHeight, behavior: 'smooth' });
    } else {
      el.scrollTop = el.scrollHeight;
    }
    lastScrollTopRef.current = el.scrollTop;
    window.requestAnimationFrame(() => {
      if (transcriptScrollRef.current) {
        lastScrollTopRef.current = transcriptScrollRef.current.scrollTop;
      }
      programmaticScrollRef.current = false;
    });
  }, []);

  const refreshKnowledge = useCallback(async (sessionId?: string) => {
    const [hw, gl, revs] = await Promise.all([
      api.listHotwords(),
      api.listGlossary(),
      api.listRevisions(sessionId),
    ]);
    setHotwords(hw);
    setGlossary(gl);
    setRevisions(revs);
  }, []);

  const loadSession = useCallback(
    async (sessionId: string) => {
      const data = await api.getSession(sessionId);
      setActiveSession(data.session);
      setSpeakers(data.speakers);
      setSegments(data.segments);
      setSelectedSpeakerId(null);
      autoScrollEnabledRef.current = true;
      setShowScrollToBottom(false);
      setOverflowWarning(
        data.speakers.length > data.session.max_speakers
          ? `发言人已达 ${data.speakers.length} 位，超过 ${data.session.max_speakers} 人上限。`
          : null
      );
      await refreshKnowledge(sessionId);
      window.requestAnimationFrame(() => snapToBottom('auto'));
    },
    [refreshKnowledge, snapToBottom]
  );

  // Close export dropdown on outside click or Escape
  useEffect(() => {
    if (!exportMenuOpen) return;
    const onPointerDown = (e: MouseEvent) => {
      if (exportMenuRef.current && !exportMenuRef.current.contains(e.target as Node)) {
        setExportMenuOpen(false);
      }
    };
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setExportMenuOpen(false);
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [exportMenuOpen]);

  useEffect(() => {
    let disposed = false;
    let pollTimer: number | null = null;

    const bootstrapOnce = async () => {
      if (bootstrappedRef.current) return;
      bootstrappedRef.current = true;
      try {
        const sessList = await api.listSessions();
        if (disposed) return;
        if (sessList.length === 0) {
          const created = await api.createSession('会议 #1', 8);
          if (disposed) return;
          setSessions([created]);
          await loadSession(created.id);
        } else {
          setSessions(sessList);
          await loadSession(sessList[0].id);
        }
        api
          .listLoopbackDevices()
          .then((info) => {
            if (disposed) return;
            const ok = info.supported && info.devices.length > 0;
            setLoopbackSupported(ok);
            if (ok) {
              setLoopbackDeviceName(info.devices[0].name);
            } else {
              setCaptureMode('mic');
            }
          })
          .catch(() => {
            if (disposed) return;
            setLoopbackSupported(false);
            setCaptureMode('mic');
          });
      } catch {
        bootstrappedRef.current = false;
      }
    };

    const pollHealth = async () => {
      if (disposed) return;
      try {
        const h = await api.health();
        if (disposed) return;
        setHealth(h);
        setBackendOnline(true);
        void bootstrapOnce();

        const ml = h.model_load;
        if (ml && !ml.ready) {
          wasModelLoadingRef.current = true;
          pollTimer = window.setTimeout(() => void pollHealth(), 800);
        } else if (wasModelLoadingRef.current) {
          wasModelLoadingRef.current = false;
          showToast('模型已就绪');
        }
      } catch {
        if (disposed) return;
        setBackendOnline(false);
        wasModelLoadingRef.current = true;
        pollTimer = window.setTimeout(() => void pollHealth(), 900);
      }
    };

    void pollHealth();
    return () => {
      disposed = true;
      if (pollTimer !== null) window.clearTimeout(pollTimer);
    };
  }, [loadSession, showToast]);

  const activeSessionId = activeSession?.id;

  useEffect(() => {
    if (!activeSessionId) return;
    let disposed = false;
    let retryTimer: number | null = null;
    let attempt = 0;

    const connect = () => {
      if (disposed) return;
      const ws = new WebSocket(createSessionWsUrl(activeSessionId));
      wsRef.current = ws;

      ws.onopen = () => {
        attempt = 0;
      };

      ws.onmessage = (ev) => {
        try {
          const msg = JSON.parse(ev.data);
          if (msg.type === 'session_state') {
            setSpeakers(msg.speakers || []);
            setSegments(msg.segments || []);
          } else if ((msg.type === 'segment_upsert' || msg.type === 'pipeline_caption') && msg.segment) {
            const seg: Segment = msg.segment;
            setSegments((prev) => {
              const idx = prev.findIndex((s) => s.id === seg.id);
              if (idx >= 0) {
                const next = [...prev];
                next[idx] = seg;
                return next;
              }
              return [...prev, seg];
            });
          } else if (msg.type === 'segment_delete' && msg.segment_id) {
            setSegments((prev) => prev.filter((s) => s.id !== msg.segment_id));
          } else if (msg.type === 'speaker_upsert' && msg.speaker) {
            const spk: Speaker = msg.speaker;
            setSpeakers((prev) => {
              const idx = prev.findIndex((s) => s.id === spk.id);
              if (idx >= 0) {
                const next = [...prev];
                next[idx] = spk;
                return next;
              }
              return [...prev, spk];
            });
          } else if (msg.type === 'speaker_delete' && msg.speaker_id) {
            setSpeakers((prev) => prev.filter((s) => s.id !== msg.speaker_id));
            setSelectedSpeakerId((cur) => (cur === msg.speaker_id ? null : cur));
          } else if (msg.type === 'speaker_overflow_warning') {
            setOverflowWarning(
              msg.message || `发言人已达 ${msg.active_count} 位，超过 ${msg.max_speakers} 人上限。`
            );
          } else if (msg.type === 'error' && msg.message) {
            showToast(msg.message);
          }
        } catch {
          // ignore non-json
        }
      };

      ws.onclose = () => {
        if (!disposed && attempt < 5) {
          attempt += 1;
          retryTimer = window.setTimeout(connect, Math.min(4000, 400 * attempt));
        }
      };
    };

    connect();
    return () => {
      disposed = true;
      if (retryTimer !== null) window.clearTimeout(retryTimer);
      wsRef.current?.close();
      wsRef.current = null;
    };
  }, [activeSessionId, showToast]);

  const stopActiveCapture = async () => {
    if (!micActive) return;
    if (captureMode === 'wasapi' && activeSession) {
      await api.stopLoopback(activeSession.id).catch(() => {});
    } else {
      micRef.current?.stop();
    }
    setMicActive(false);
    setMicLevel(0);
  };

  const toggleMic = async () => {
    if (micBusyRef.current) return;
    micBusyRef.current = true;
    try {
      if (micActive) {
        await stopActiveCapture();
        showToast(captureMode === 'wasapi' ? '已停止内录' : '已停止收音');
        return;
      }

      if (captureMode === 'wasapi') {
        if (!activeSession) return;
        const res = await api.startLoopback(activeSession.id);
        setLoopbackDeviceName(res.device_name || loopbackDeviceName);
        setMicActive(true);
        autoScrollEnabledRef.current = true;
        setShowScrollToBottom(false);
        showToast('已开始内录');
        return;
      }

      const streamer = new MicStreamer();
      micRef.current = streamer;
      await streamer.start((pcmBuffer, rms) => {
        const now = performance.now();
        if (now - lastLevelAtRef.current > 120) {
          lastLevelAtRef.current = now;
          setMicLevel(Math.min(1, rms * 10));
        }
        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(pcmBuffer);
        }
      });
      setMicActive(true);
      autoScrollEnabledRef.current = true;
      setShowScrollToBottom(false);
      showToast('已开始收音');
    } catch (err) {
      showToast(`无法开始收音: ${(err as Error).message}`);
    } finally {
      micBusyRef.current = false;
    }
  };

  const handleNewSession = async () => {
    await stopActiveCapture();
    const created = await api.createSession(`会议 #${sessions.length + 1}`, 8);
    setSessions((prev) => [created, ...prev]);
    await loadSession(created.id);
    showToast('已新建会议');
  };

  const handleDeleteSession = async () => {
    if (!activeSession) return;
    const ok = window.confirm(`确定删除「${activeSession.title}」吗？该会议的转写记录将一并移除。`);
    if (!ok) return;
    try {
      await stopActiveCapture();
      const deletedId = activeSession.id;
      await api.deleteSession(deletedId);
      const remaining = sessions.filter((s) => s.id !== deletedId);
      if (remaining.length > 0) {
        setSessions(remaining);
        await loadSession(remaining[0].id);
      } else {
        const created = await api.createSession('会议 #1', 8);
        setSessions([created]);
        await loadSession(created.id);
      }
      showToast('已删除会议');
    } catch (err) {
      showToast(`删除失败: ${(err as Error).message}`);
    }
  };

  const handleDeleteSpeaker = async (spk: Speaker) => {
    if (!activeSession) return;
    const msg =
      spk.utterance_count > 0
        ? `确定删除发言人「${spk.display_name}」吗？其名下的 ${spk.utterance_count} 条记录也会一并删除。`
        : `确定删除发言人「${spk.display_name}」吗？`;
    if (!window.confirm(msg)) return;
    try {
      const res = await api.deleteSpeaker(activeSession.id, spk.id);
      setSpeakers((prev) => prev.filter((s) => s.id !== spk.id));
      if (res.removed_segment_ids.length > 0) {
        const removedSet = new Set(res.removed_segment_ids);
        setSegments((prev) => prev.filter((seg) => !removedSet.has(seg.id)));
      }
      if (selectedSpeakerId === spk.id) setSelectedSpeakerId(null);
      showToast('已删除发言人');
    } catch (err) {
      showToast(`删除发言人失败: ${(err as Error).message}`);
    }
  };

  const handleEditSegment = async (
    segmentId: string,
    payload: { source_text?: string; translated_text?: string; speaker_id?: string; confirm?: boolean }
  ) => {
    if (!activeSession) return;
    try {
      const res = await api.editSegment(activeSession.id, segmentId, payload);
      setSegments((prev) => prev.map((s) => (s.id === segmentId ? res.segment : s)));
      if (payload.speaker_id) {
        showToast('已更改发言人');
      } else {
        showToast('已保存');
      }
      await refreshKnowledge(activeSession.id);
    } catch (err) {
      showToast(`保存失败: ${(err as Error).message}`);
      throw err;
    }
  };

  const handleDeleteSegment = async (segmentId: string) => {
    if (!activeSession) return;
    try {
      const res = await api.deleteSegment(activeSession.id, segmentId);
      setSegments((prev) => prev.filter((s) => s.id !== segmentId));
      if (res.speaker_updates && res.speaker_updates.length > 0) {
        setSpeakers((prev) => {
          const map = new Map(prev.map((sp) => [sp.id, sp]));
          for (const u of res.speaker_updates!) map.set(u.id, u);
          return Array.from(map.values());
        });
      }
      showToast('已删除');
    } catch (err) {
      showToast(`删除失败: ${(err as Error).message}`);
    }
  };

  const handleMergeSegmentUp = async (segmentId: string) => {
    if (!activeSession) return;
    try {
      const res = await api.mergeSegmentUp(activeSession.id, segmentId);
      setSegments((prev) =>
        prev
          .filter((s) => s.id !== res.removed_segment_id)
          .map((s) => (s.id === res.segment.id ? res.segment : s))
      );
      if (res.speaker_updates && res.speaker_updates.length > 0) {
        setSpeakers((prev) => {
          const map = new Map(prev.map((sp) => [sp.id, sp]));
          for (const u of res.speaker_updates!) map.set(u.id, u);
          return Array.from(map.values());
        });
      }
      showToast('已合并到上一句');
      await refreshKnowledge(activeSession.id);
    } catch (err) {
      showToast(`合并失败: ${(err as Error).message}`);
    }
  };

  const handleResolveCandidate = async (segmentId: string, action: 'accept' | 'reject') => {
    if (!activeSession) return;
    const updated = await api.resolveCandidate(activeSession.id, segmentId, action);
    setSegments((prev) => prev.map((s) => (s.id === segmentId ? updated : s)));
    showToast(action === 'accept' ? '已采用新译文' : '已保留当前译文');
    await refreshKnowledge(activeSession.id);
  };

  const handleExport = (fmt: 'srt' | 'csv' | 'jsonl') => {
    if (!activeSession) return;
    setExportMenuOpen(false);
    const url = api.getSessionExportUrl(activeSession.id, fmt);
    const a = document.createElement('a');
    a.href = url;
    a.download = '';
    document.body.appendChild(a);
    a.click();
    a.remove();
  };

  const openInspector = (tab: InspectorTab) => {
    if (inspectorOpen && inspectorTab === tab) {
      setInspectorOpen(false);
    } else {
      setInspectorTab(tab);
      setInspectorOpen(true);
    }
  };

  const visibleSegments = selectedSpeakerId
    ? segments.filter((s) => s.speaker_id === selectedSpeakerId)
    : segments;

  // Distinguish user upward scroll from rapid content-height bursts so tracking never breaks.
  const handleTranscriptWheel = useCallback((e: React.WheelEvent<HTMLDivElement>) => {
    const el = transcriptScrollRef.current;
    if (!el) return;
    if (e.deltaY < 0) {
      const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
      if (distanceFromBottom > 12 || el.scrollTop > 0) {
        autoScrollEnabledRef.current = false;
        setShowScrollToBottom(true);
      }
    }
  }, []);

  const handleTranscriptScroll = useCallback(() => {
    const el = transcriptScrollRef.current;
    if (!el) return;
    if (programmaticScrollRef.current) {
      lastScrollTopRef.current = el.scrollTop;
      return;
    }
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    const scrolledUp = el.scrollTop < lastScrollTopRef.current - 3;
    lastScrollTopRef.current = el.scrollTop;

    if (distanceFromBottom <= 48) {
      autoScrollEnabledRef.current = true;
      setShowScrollToBottom(false);
    } else if (scrolledUp) {
      autoScrollEnabledRef.current = false;
      setShowScrollToBottom(true);
    } else if (autoScrollEnabledRef.current) {
      // Content grew underneath while tracking was active: stay locked to bottom.
      snapToBottom('auto');
    }
  }, [snapToBottom]);

  const scrollToLatest = useCallback(
    (behavior: ScrollBehavior = 'smooth') => {
      autoScrollEnabledRef.current = true;
      setShowScrollToBottom(false);
      snapToBottom(behavior);
    },
    [snapToBottom]
  );

  // ResizeObserver tracks every burst of new rows AND textarea auto-height growth.
  useEffect(() => {
    const contentEl = transcriptContentRef.current;
    if (!contentEl || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      if (autoScrollEnabledRef.current) {
        snapToBottom('auto');
      }
    });
    observer.observe(contentEl);
    return () => observer.disconnect();
  }, [visibleSegments.length > 0, snapToBottom]);

  const latestSeg = visibleSegments[visibleSegments.length - 1];
  const scrollTrigger = `${visibleSegments.length}:${latestSeg?.id ?? ''}:${latestSeg?.version ?? 0}:${latestSeg?.source_text.length ?? 0}:${latestSeg?.translated_text.length ?? 0}`;
  useEffect(() => {
    if (!autoScrollEnabledRef.current) return;
    const raf = window.requestAnimationFrame(() => {
      if (autoScrollEnabledRef.current) {
        snapToBottom('auto');
      }
    });
    return () => window.cancelAnimationFrame(raf);
  }, [scrollTrigger, micActive, snapToBottom]);

  const modelLoad = health?.model_load;
  const isModelLoading = !backendOnline || Boolean(modelLoad && !modelLoad.ready);
  const loadPct = modelLoad?.progress ?? 0;

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-wordmark">LinguaDesk</span>
          <select
            className="session-select"
            value={activeSession?.id || ''}
            onChange={(e) => void loadSession(e.target.value)}
            aria-label="选择会议"
          >
            {sessions.map((s) => (
              <option key={s.id} value={s.id}>
                {s.title}
              </option>
            ))}
          </select>
          <button className="btn btn-sm" onClick={() => void handleNewSession()} title="新建会议">
            <Plus size={14} />
          </button>
          <button
            className="btn btn-sm btn-danger-outline"
            disabled={!activeSession}
            onClick={() => void handleDeleteSession()}
            title="删除当前会议"
          >
            <Trash2 size={14} />
          </button>
        </div>

        <div className="topbar-center">
          <select
            className="select"
            value={captureMode}
            disabled={micActive}
            onChange={(e) => setCaptureMode(e.target.value as 'wasapi' | 'mic')}
            title={captureMode === 'wasapi' && loopbackDeviceName ? `输入设备：${loopbackDeviceName}` : '选择音频输入'}
            style={{ height: 36 }}
          >
            {loopbackSupported && <option value="wasapi">本机内录</option>}
            <option value="mic">麦克风</option>
          </select>

          <button
            className={`btn ${micActive ? 'btn-danger' : 'btn-primary'}`}
            disabled={!micActive && isModelLoading}
            onClick={() => void toggleMic()}
            title={isModelLoading ? '模型加载完成后即可开始' : undefined}
          >
            {!micActive && isModelLoading ? (
              <Loader2 size={15} className="spin-icon" />
            ) : micActive ? (
              <MicOff size={15} />
            ) : (
              <Mic size={15} />
            )}
            {!micActive && isModelLoading
              ? !backendOnline
                ? '连接服务中…'
                : `加载模型 ${loadPct}%`
              : micActive
                ? captureMode === 'wasapi'
                  ? '停止内录'
                  : '停止收音'
                : captureMode === 'wasapi'
                  ? '开始内录'
                  : '开始收音'}
            {micActive && (
              <span className="wave-bars" aria-hidden="true">
                <span className="wave-bar" style={{ height: `${Math.max(4, Math.round(micLevel * 12))}px` }} />
                <span className="wave-bar" style={{ height: `${Math.max(5, Math.round(micLevel * 16))}px` }} />
                <span className="wave-bar" style={{ height: `${Math.max(4, Math.round(micLevel * 10))}px` }} />
              </span>
            )}
          </button>

          <button className="btn" disabled={isModelLoading} onClick={() => fileInputRef.current?.click()}>
            <Upload size={15} /> 导入音频
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept=".wav,audio/wav"
            style={{ display: 'none' }}
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file && activeSession) {
                void api.uploadAudio(activeSession.id, file).then(() => {
                  showToast(`已导入：${file.name}`);
                  return loadSession(activeSession.id);
                });
              }
              e.target.value = '';
            }}
          />

          <div className="export-dropdown" ref={exportMenuRef}>
            <button
              className="btn"
              disabled={!activeSession || segments.length === 0}
              onClick={() => setExportMenuOpen((v) => !v)}
              title={activeSession ? `导出「${activeSession.title}」` : '导出'}
            >
              <Download size={15} /> 导出 <ChevronDown size={14} />
            </button>
            {exportMenuOpen && activeSession && (
              <div className="export-menu" role="menu">
                <button className="export-menu-item" role="menuitem" onClick={() => handleExport('srt')}>
                  SRT 双语字幕 (.srt)
                </button>
                <button className="export-menu-item" role="menuitem" onClick={() => handleExport('csv')}>
                  CSV 表格 (.csv)
                </button>
                <button className="export-menu-item" role="menuitem" onClick={() => handleExport('jsonl')}>
                  JSONL (.jsonl)
                </button>
              </div>
            )}
          </div>
        </div>

        <div className="topbar-right">
          <div className="segmented" role="tablist" aria-label="侧栏视图">
            <button
              className={`segmented-item ${inspectorOpen && inspectorTab === 'speakers' ? 'active' : ''}`}
              onClick={() => openInspector('speakers')}
            >
              发言人 ({speakers.length}/{activeSession?.max_speakers || 8})
            </button>
            <button
              className={`segmented-item ${inspectorOpen && inspectorTab === 'knowledge' ? 'active' : ''}`}
              onClick={() => openInspector('knowledge')}
            >
              词库
            </button>
            <button
              className={`segmented-item ${inspectorOpen && inspectorTab === 'revisions' ? 'active' : ''}`}
              onClick={() => openInspector('revisions')}
            >
              修订 ({revisions.length})
            </button>
          </div>
          <button
            className="btn btn-subtle"
            onClick={() => setInspectorOpen((v) => !v)}
            title={inspectorOpen ? '收起侧栏' : '展开侧栏'}
          >
            {inspectorOpen ? <PanelRightClose size={16} /> : <PanelRightOpen size={16} />}
          </button>
        </div>
      </header>

      {isModelLoading && (
        <div className="model-load-banner" role="status" aria-live="polite">
          <div className="model-load-top">
            <div className="model-load-title">
              <Loader2 size={16} className="spin-icon" />
              <strong>
                {!backendOnline ? '正在连接本地服务…' : `正在加载模型 (${loadPct}%)`}
              </strong>
              <span className="model-load-detail">
                {!backendOnline ? '就绪后自动连接' : modelLoad?.current_model || '初始化中…'}
              </span>
            </div>
            <div className="model-load-meta">
              {backendOnline && modelLoad ? `${modelLoad.elapsed_s.toFixed(1)}s` : ''}
            </div>
          </div>
          <div className="model-load-track">
            <div
              className={`model-load-bar ${!backendOnline ? 'indeterminate' : ''}`}
              style={{ width: backendOnline ? `${Math.max(4, loadPct)}%` : '35%' }}
            />
          </div>
          {backendOnline && modelLoad && modelLoad.steps.length > 0 && (
            <div className="model-load-steps">
              {modelLoad.steps.map((step) => (
                <span key={step.id} className={`load-step-pill status-${step.status}`}>
                  {step.status === 'done' ? (
                    <CheckCircle2 size={12} />
                  ) : step.status === 'loading' ? (
                    <Loader2 size={12} className="spin-icon" />
                  ) : (
                    <span className="load-step-dot" />
                  )}
                  <span>{step.label}</span>
                  {step.status === 'done' && step.ms > 0 && (
                    <span className="load-step-ms">{(step.ms / 1000).toFixed(1)}s</span>
                  )}
                </span>
              ))}
            </div>
          )}
        </div>
      )}

      {overflowWarning && (
        <div className="overflow-banner">
          <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <AlertTriangle size={16} />
            {overflowWarning}
          </span>
          <button className="btn btn-sm" onClick={() => setOverflowWarning(null)}>
            知道了
          </button>
        </div>
      )}

      <div className="workspace">
        <main className="stage">
          <div
            className="transcript-scroll"
            ref={transcriptScrollRef}
            onScroll={handleTranscriptScroll}
            onWheel={handleTranscriptWheel}
          >
            {visibleSegments.length === 0 ? (
              <div className="empty-stage">
                <h2>准备就绪</h2>
                <p>点击上方「开始内录」或「导入音频」即可开始转写和翻译。</p>
              </div>
            ) : (
              <div className="transcript-column" ref={transcriptContentRef}>
                {visibleSegments.map((seg, idx) => (
                  <SegmentCard
                    key={seg.id}
                    segment={seg}
                    speakers={speakers}
                    canMergeUp={!selectedSpeakerId && idx > 0}
                    onEdit={handleEditSegment}
                    onResolveCandidate={handleResolveCandidate}
                    onMergeUp={handleMergeSegmentUp}
                    onDelete={handleDeleteSegment}
                  />
                ))}
              </div>
            )}
          </div>

          {showScrollToBottom && visibleSegments.length > 0 && (
            <button
              className="scroll-latest-btn"
              onClick={() => scrollToLatest('smooth')}
              title="回到最新"
            >
              <ArrowDown size={14} /> 回到最新
            </button>
          )}
        </main>

        {inspectorOpen && (
          <RightPanel
            activeTab={inspectorTab}
            speakers={speakers}
            maxSpeakers={activeSession?.max_speakers || 8}
            selectedSpeakerId={selectedSpeakerId}
            onSelectSpeaker={setSelectedSpeakerId}
            onRenameSpeaker={async (spkId, name) => {
              if (!activeSession) return;
              const updated = await api.renameSpeaker(activeSession.id, spkId, name);
              setSpeakers((prev) => prev.map((s) => (s.id === spkId ? updated : s)));
              await loadSession(activeSession.id);
              showToast('已重命名');
            }}
            onConfirmSpeaker={async (spkId) => {
              if (!activeSession) return;
              const updated = await api.confirmSpeaker(activeSession.id, spkId);
              setSpeakers((prev) => prev.map((s) => (s.id === spkId ? updated : s)));
              await loadSession(activeSession.id);
              showToast('已确认发言人');
            }}
            onDeleteSpeaker={handleDeleteSpeaker}
            hotwords={hotwords}
            glossary={glossary}
            revisions={revisions}
            onAddHotword={async (phrase) => {
              await api.addHotword(phrase);
              await refreshKnowledge(activeSession?.id);
              showToast('已添加');
            }}
            onDeleteHotword={async (id) => {
              await api.deleteHotword(id);
              await refreshKnowledge(activeSession?.id);
            }}
            onAddGlossary={async (src, tgt, s, t) => {
              await api.addGlossary(src, tgt, s, t);
              await refreshKnowledge(activeSession?.id);
              showToast('已添加');
            }}
            onDeleteGlossary={async (id) => {
              await api.deleteGlossary(id);
              await refreshKnowledge(activeSession?.id);
            }}
            onClose={() => setInspectorOpen(false)}
          />
        )}
      </div>

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
};
