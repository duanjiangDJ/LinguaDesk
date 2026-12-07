import React, { useState } from 'react';
import { Check, Edit2, Users, AlertTriangle } from 'lucide-react';
import type { Speaker } from '../lib/types';

interface Props {
  speakers: Speaker[];
  maxSpeakers: number;
  selectedSpeakerId: string | null;
  onSelectSpeaker: (id: string | null) => void;
  onRename: (speakerId: string, name: string) => Promise<void>;
  onConfirm: (speakerId: string) => Promise<void>;
}

export const SpeakerSidebar: React.FC<Props> = ({
  speakers,
  maxSpeakers,
  selectedSpeakerId,
  onSelectSpeaker,
  onRename,
  onConfirm,
}) => {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftName, setDraftName] = useState('');

  const startEdit = (spk: Speaker) => {
    setEditingId(spk.id);
    setDraftName(spk.display_name);
  };

  const commitEdit = async (spkId: string) => {
    if (draftName.trim()) {
      await onRename(spkId, draftName.trim());
    }
    setEditingId(null);
  };

  return (
    <aside className="sidebar">
      <div className="panel-header">
        <span style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          <Users size={15} />
          发言人名册 ({speakers.length}/{maxSpeakers})
        </span>
        {selectedSpeakerId && (
          <button className="btn btn-sm btn-ghost" onClick={() => onSelectSpeaker(null)}>
            全部
          </button>
        )}
      </div>

      <div className="panel-scroll">
        {speakers.length === 0 ? (
          <div style={{ color: 'var(--text-light)', fontSize: 12.5, padding: '12px 4px' }}>
            暂无发言人。点击顶部「开始麦克风」或「演练多语会议」后，系统将自动按音色区分 8 名以内发言人。
          </div>
        ) : (
          speakers.map((spk) => {
            const isSelected = selectedSpeakerId === spk.id;
            return (
              <div
                key={spk.id}
                className={`speaker-item ${spk.state}`}
                style={{
                  outline: isSelected ? '2px solid var(--accent)' : undefined,
                  cursor: 'pointer',
                }}
                onClick={() => onSelectSpeaker(isSelected ? null : spk.id)}
              >
                <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                  <div style={{ display: 'flex', alignItems: 'center', gap: 7, minWidth: 0 }}>
                    <span className="speaker-dot" style={{ background: spk.color }} />
                    {editingId === spk.id ? (
                      <input
                        className="input"
                        style={{ padding: '3px 6px', fontSize: 12, width: 120 }}
                        value={draftName}
                        autoFocus
                        onClick={(e) => e.stopPropagation()}
                        onChange={(e) => setDraftName(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === 'Enter') void commitEdit(spk.id);
                          if (e.key === 'Escape') setEditingId(null);
                        }}
                      />
                    ) : (
                      <strong style={{ fontSize: 13, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                        {spk.display_name}
                      </strong>
                    )}
                  </div>

                  <div style={{ display: 'flex', gap: 4 }} onClick={(e) => e.stopPropagation()}>
                    {editingId === spk.id ? (
                      <button className="btn btn-sm btn-primary" onClick={() => void commitEdit(spk.id)}>
                        <Check size={12} />
                      </button>
                    ) : (
                      <button
                        className="btn btn-sm btn-ghost"
                        title="重命名发言人"
                        onClick={() => startEdit(spk)}
                      >
                        <Edit2 size={12} />
                      </button>
                    )}
                  </div>
                </div>

                <div
                  style={{
                    marginTop: 6,
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    fontSize: 11.5,
                    color: 'var(--text-muted)',
                  }}
                >
                  <span>
                    {spk.utterance_count} 轮 · 置信 {(spk.avg_confidence * 100).toFixed(0)}%
                  </span>
                  {spk.state === 'pending' && (
                    <button
                      className="btn btn-sm"
                      style={{ padding: '2px 7px', fontSize: 11, borderColor: '#f59e0b', color: '#b45309' }}
                      onClick={(e) => {
                        e.stopPropagation();
                        void onConfirm(spk.id);
                      }}
                    >
                      待确认 · 点此确认
                    </button>
                  )}
                  {spk.state === 'overflow' && (
                    <span className="pill pill-rose" style={{ padding: '1px 6px', fontSize: 11 }}>
                      <AlertTriangle size={11} /> 超8人
                    </span>
                  )}
                </div>
              </div>
            );
          })
        )}
      </div>
    </aside>
  );
};
