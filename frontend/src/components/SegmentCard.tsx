import React, { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { ArrowUpToLine, Check, Pencil, Trash2 } from 'lucide-react';
import type { Segment, Speaker } from '../lib/types';

interface Props {
  segment: Segment;
  speakers: Speaker[];
  canMergeUp: boolean;
  onEdit: (
    segmentId: string,
    payload: { source_text?: string; translated_text?: string; speaker_id?: string; confirm?: boolean }
  ) => Promise<void>;
  onResolveCandidate: (segmentId: string, action: 'accept' | 'reject') => Promise<void>;
  onMergeUp: (segmentId: string) => Promise<void>;
  onDelete: (segmentId: string) => Promise<void>;
}

function autoResize(el: HTMLTextAreaElement | null) {
  if (!el) return;
  el.style.height = '0px';
  el.style.height = `${Math.max(26, el.scrollHeight)}px`;
}

export const SegmentCard: React.FC<Props> = ({
  segment,
  speakers,
  canMergeUp,
  onEdit,
  onResolveCandidate,
  onMergeUp,
  onDelete,
}) => {
  const [srcDraft, setSrcDraft] = useState(segment.source_text);
  const [tgtDraft, setTgtDraft] = useState(segment.translated_text);
  const [focusedField, setFocusedField] = useState<'src' | 'tgt' | null>(null);
  const [saving, setSaving] = useState(false);

  const srcRef = useRef<HTMLTextAreaElement | null>(null);
  const tgtRef = useRef<HTMLTextAreaElement | null>(null);

  useEffect(() => {
    if (focusedField !== 'src') {
      setSrcDraft(segment.source_text);
    }
  }, [segment.source_text, focusedField]);

  useEffect(() => {
    if (focusedField !== 'tgt') {
      setTgtDraft(segment.translated_text);
    }
  }, [segment.translated_text, focusedField]);

  useLayoutEffect(() => {
    autoResize(srcRef.current);
    autoResize(tgtRef.current);
  }, [srcDraft, tgtDraft]);

  useEffect(() => {
    const onResize = () => {
      autoResize(srcRef.current);
      autoResize(tgtRef.current);
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, []);

  const speakerObj = speakers.find((s) => s.id === segment.speaker_id);
  const speakerColor = speakerObj?.color || '#1d4ed8';
  const isDraft = segment.text_state === 'draft';
  const isEdited = segment.text_state === 'edited' || segment.lock_state === 'human_edited';
  const isConfirmed = segment.lock_state === 'human_confirmed';
  const isLocked = isEdited || isConfirmed;

  const commitField = async (field: 'src' | 'tgt') => {
    setFocusedField((cur) => (cur === field ? null : cur));
    if (isDraft || saving) return;

    const nextSrc = srcDraft.trim();
    const nextTgt = tgtDraft.trim();
    const payload: { source_text?: string; translated_text?: string } = {};

    if (field === 'src' && nextSrc && nextSrc !== segment.source_text) {
      payload.source_text = nextSrc;
    } else if (field === 'src' && !nextSrc) {
      setSrcDraft(segment.source_text);
      return;
    }

    if (field === 'tgt' && nextTgt && nextTgt !== segment.translated_text) {
      payload.translated_text = nextTgt;
    } else if (field === 'tgt' && !nextTgt) {
      setTgtDraft(segment.translated_text);
      return;
    }

    if (Object.keys(payload).length === 0) return;

    setSaving(true);
    try {
      await onEdit(segment.id, payload);
    } catch {
      if (field === 'src') setSrcDraft(segment.source_text);
      if (field === 'tgt') setTgtDraft(segment.translated_text);
    } finally {
      setSaving(false);
    }
  };

  const handleKeyDown = (field: 'src' | 'tgt', e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      if (field === 'src') setSrcDraft(segment.source_text);
      if (field === 'tgt') setTgtDraft(segment.translated_text);
      (e.currentTarget as HTMLTextAreaElement).blur();
    } else if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      (e.currentTarget as HTMLTextAreaElement).blur();
    }
  };

  return (
    <article
      className={`utterance-row ${isDraft ? 'state-draft' : ''} ${isLocked ? 'state-locked' : ''}`}
      style={{ borderLeftColor: speakerColor }}
    >
      <div className="utterance-header">
        <div className="utterance-speaker-group">
          <select
            className="speaker-select-inline"
            value={segment.speaker_id}
            onChange={(e) => void onEdit(segment.id, { speaker_id: e.target.value })}
            title="切换发言人"
          >
            {speakers.map((s) => (
              <option key={s.id} value={s.id}>
                {s.display_name}
              </option>
            ))}
            {!speakerObj && <option value={segment.speaker_id}>{segment.speaker_name}</option>}
          </select>

          {saving ? (
            <span className="status-label draft">保存中…</span>
          ) : isDraft ? (
            <span className="status-label draft">识别中…</span>
          ) : isEdited ? (
            <span className="status-label locked">
              <Pencil size={12} /> 已编辑
            </span>
          ) : isConfirmed ? (
            <span className="status-label locked">
              <Check size={13} /> 已确认
            </span>
          ) : null}

          {segment.speaker_state === 'pending' && (
            <span className="status-label pending">待确认</span>
          )}
          {segment.speaker_state === 'overflow' && (
            <span className="status-label overflow">超过人数上限</span>
          )}
        </div>

        <div className="utterance-actions">
          {!isDraft && canMergeUp && (
            <button
              className="btn btn-subtle"
              disabled={saving}
              onClick={async () => {
                setSaving(true);
                try {
                  await onMergeUp(segment.id);
                } finally {
                  setSaving(false);
                }
              }}
              title="合并到上一句"
            >
              <ArrowUpToLine size={14} /> 向上合并
            </button>
          )}
          <button
            className="btn btn-subtle btn-danger-subtle"
            disabled={saving}
            onClick={async () => {
              setSaving(true);
              try {
                await onDelete(segment.id);
              } finally {
                setSaving(false);
              }
            }}
            title="删除"
          >
            <Trash2 size={14} /> 删除
          </button>
        </div>
      </div>

      <div className="bilingual-grid">
        <div className="bilingual-col">
          <textarea
            ref={srcRef}
            className="inline-editor inline-editor-src"
            rows={1}
            readOnly={isDraft}
            value={srcDraft}
            aria-label="原文"
            title={isDraft ? '识别中…' : '点击编辑原文'}
            onFocus={() => setFocusedField('src')}
            onChange={(e) => setSrcDraft(e.target.value)}
            onBlur={() => void commitField('src')}
            onKeyDown={(e) => handleKeyDown('src', e)}
          />
        </div>
        <div className="bilingual-col">
          <textarea
            ref={tgtRef}
            className="inline-editor inline-editor-tgt"
            rows={1}
            readOnly={isDraft}
            value={tgtDraft}
            aria-label="译文"
            title={isDraft ? '翻译中…' : '点击编辑译文'}
            onFocus={() => setFocusedField('tgt')}
            onChange={(e) => setTgtDraft(e.target.value)}
            onBlur={() => void commitField('tgt')}
            onKeyDown={(e) => handleKeyDown('tgt', e)}
          />
        </div>
      </div>

      {(segment.hotword_hits.length > 0 || segment.glossary_hits.length > 0) && (
        <div className="utterance-meta-footnote">
          {segment.hotword_hits.length > 0 && (
            <span style={{ color: 'var(--accent)' }}>关键词识别：{segment.hotword_hits.join('、')}</span>
          )}
          {segment.glossary_hits.length > 0 && (
            <span style={{ color: 'var(--emerald)' }}>关键词翻译：{segment.glossary_hits.join('、')}</span>
          )}
        </div>
      )}

      {segment.pending_candidate && (
        <div className="candidate-banner">
          <div style={{ flex: 1, minWidth: 220 }}>
            <div style={{ fontSize: 13, fontWeight: 700, color: '#92400e', marginBottom: 3 }}>
              有新译文可供替换
            </div>
            <div style={{ fontSize: 15, color: '#451a03' }}>{segment.pending_candidate.translated_text}</div>
          </div>
          <div style={{ display: 'flex', gap: 8 }}>
            <button className="btn btn-sm btn-primary" onClick={() => void onResolveCandidate(segment.id, 'accept')}>
              采用
            </button>
            <button className="btn btn-sm" onClick={() => void onResolveCandidate(segment.id, 'reject')}>
              保留当前
            </button>
          </div>
        </div>
      )}
    </article>
  );
};
