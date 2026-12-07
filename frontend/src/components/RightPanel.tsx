import React, { useState } from 'react';
import { Check, Edit2, Plus, Trash2, X } from 'lucide-react';
import type {
  GlossaryEntry,
  HotwordEntry,
  RevisionRecord,
  Speaker,
} from '../lib/types';

export type InspectorTab = 'speakers' | 'knowledge' | 'revisions';

interface Props {
  activeTab: InspectorTab;
  speakers: Speaker[];
  maxSpeakers: number;
  selectedSpeakerId: string | null;
  onSelectSpeaker: (id: string | null) => void;
  onRenameSpeaker: (speakerId: string, name: string) => Promise<void>;
  onConfirmSpeaker: (speakerId: string) => Promise<void>;
  onDeleteSpeaker: (speaker: Speaker) => Promise<void>;
  hotwords: HotwordEntry[];
  glossary: GlossaryEntry[];
  revisions: RevisionRecord[];
  onAddHotword: (phrase: string) => Promise<void>;
  onDeleteHotword: (id: string) => Promise<void>;
  onAddGlossary: (src: string, tgt: string, srcLang: string, tgtLang: string) => Promise<void>;
  onDeleteGlossary: (id: string) => Promise<void>;
  onClose: () => void;
}

const FIELD_LABELS: Record<string, string> = {
  source_text: '原文',
  translated_text: '译文',
  speaker_id: '发言人',
  speaker_state: '发言人状态',
  lock_state: '状态',
};

export const RightPanel: React.FC<Props> = ({
  activeTab,
  speakers,
  maxSpeakers,
  selectedSpeakerId,
  onSelectSpeaker,
  onRenameSpeaker,
  onConfirmSpeaker,
  onDeleteSpeaker,
  hotwords,
  glossary,
  revisions,
  onAddHotword,
  onDeleteHotword,
  onAddGlossary,
  onDeleteGlossary,
  onClose,
}) => {
  const [editingSpkId, setEditingSpkId] = useState<string | null>(null);
  const [spkNameDraft, setSpkNameDraft] = useState('');
  const [hwInput, setHwInput] = useState('');
  const [glSrc, setGlSrc] = useState('');
  const [glTgt, setGlTgt] = useState('');
  const [glDir, setGlDir] = useState<'zh-en' | 'en-zh'>('zh-en');

  const titles: Record<InspectorTab, string> = {
    speakers: `发言人 (${speakers.length}/${maxSpeakers})`,
    knowledge: '词库',
    revisions: `修订 (${revisions.length})`,
  };

  return (
    <aside className="inspector">
      <div className="inspector-header">
        <h3>{titles[activeTab]}</h3>
        <button className="btn btn-subtle" onClick={onClose} title="收起侧栏">
          <X size={16} />
        </button>
      </div>

      <div className="inspector-body">
        {activeTab === 'speakers' && (
          <div>
            {selectedSpeakerId && (
              <div style={{ marginBottom: 10 }}>
                <button className="btn btn-sm" onClick={() => onSelectSpeaker(null)}>
                  显示全部发言人
                </button>
              </div>
            )}
            {speakers.length === 0 ? (
              <p style={{ fontSize: 13, color: 'var(--ink-muted)', lineHeight: 1.6 }}>
                开始收音后会自动区分发言人。
              </p>
            ) : (
              speakers.map((spk) => {
                const selected = selectedSpeakerId === spk.id;
                return (
                  <div
                    key={spk.id}
                    className="list-row"
                    style={{
                      cursor: 'pointer',
                      background: selected ? 'var(--accent-soft)' : undefined,
                      paddingLeft: selected ? 8 : 0,
                      paddingRight: selected ? 8 : 0,
                      borderRadius: selected ? 6 : 0,
                    }}
                    onClick={() => onSelectSpeaker(selected ? null : spk.id)}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 8, minWidth: 0 }}>
                        <span className="speaker-dot" style={{ background: spk.color }} />
                        {editingSpkId === spk.id ? (
                          <input
                            className="input"
                            style={{ width: 145, padding: '3px 7px' }}
                            value={spkNameDraft}
                            autoFocus
                            onClick={(e) => e.stopPropagation()}
                            onChange={(e) => setSpkNameDraft(e.target.value)}
                            onKeyDown={(e) => {
                              if (e.key === 'Enter' && spkNameDraft.trim()) {
                                void onRenameSpeaker(spk.id, spkNameDraft.trim()).then(() => setEditingSpkId(null));
                              }
                              if (e.key === 'Escape') setEditingSpkId(null);
                            }}
                          />
                        ) : (
                          <strong style={{ fontSize: 14, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                            {spk.display_name}
                          </strong>
                        )}
                      </div>
                      <div style={{ display: 'flex', alignItems: 'center', gap: 2 }} onClick={(e) => e.stopPropagation()}>
                        {editingSpkId === spk.id ? (
                          <button
                            className="btn btn-sm btn-primary"
                            onClick={() => {
                              if (spkNameDraft.trim()) {
                                void onRenameSpeaker(spk.id, spkNameDraft.trim()).then(() => setEditingSpkId(null));
                              }
                            }}
                          >
                            <Check size={13} />
                          </button>
                        ) : (
                          <>
                            <button
                              className="btn btn-subtle"
                              onClick={() => {
                                setEditingSpkId(spk.id);
                                setSpkNameDraft(spk.display_name);
                              }}
                              title="重命名"
                            >
                              <Edit2 size={13} />
                            </button>
                            <button
                              className="btn btn-subtle btn-danger-subtle"
                              onClick={() => void onDeleteSpeaker(spk)}
                              title="删除发言人"
                            >
                              <Trash2 size={13} />
                            </button>
                          </>
                        )}
                      </div>
                    </div>
                    <div
                      style={{
                        marginTop: 5,
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                        fontSize: 13,
                        color: 'var(--ink-muted)',
                      }}
                    >
                      <span>{spk.utterance_count} 句</span>
                      {spk.state === 'pending' && (
                        <button
                          className="btn btn-sm"
                          style={{ height: 26, borderColor: '#d97706', color: '#b45309' }}
                          onClick={(e) => {
                            e.stopPropagation();
                            void onConfirmSpeaker(spk.id);
                          }}
                        >
                          确认
                        </button>
                      )}
                      {spk.state === 'overflow' && (
                        <span style={{ color: 'var(--rose)', fontWeight: 700 }}>超过上限</span>
                      )}
                    </div>
                  </div>
                );
              })
            )}
          </div>
        )}

        {activeTab === 'knowledge' && (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 22 }}>
            <section>
              <div style={{ fontSize: 14, fontWeight: 700, marginBottom: 8 }}>关键词识别</div>
              <div style={{ display: 'flex', gap: 6, marginBottom: 10 }}>
                <input
                  className="input"
                  style={{ flex: 1 }}
                  placeholder="人名、品牌或专有名词"
                  value={hwInput}
                  onChange={(e) => setHwInput(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === 'Enter' && hwInput.trim()) {
                      void onAddHotword(hwInput.trim()).then(() => setHwInput(''));
                    }
                  }}
                />
                <button
                  className="btn btn-sm btn-primary"
                  onClick={() => {
                    if (hwInput.trim()) void onAddHotword(hwInput.trim()).then(() => setHwInput(''));
                  }}
                >
                  <Plus size={14} />
                </button>
              </div>
              {hotwords.map((h) => (
                <div key={h.id} className="list-row" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontSize: 14 }}>{h.phrase}</span>
                  <button className="btn btn-subtle" onClick={() => void onDeleteHotword(h.id)} title="删除">
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
              {hotwords.length === 0 && <div style={{ fontSize: 13, color: 'var(--ink-muted)' }}>暂无条目</div>}
            </section>

            <section>
              <div style={{ fontSize: 14, fontWeight: 700, marginBottom: 8 }}>关键词翻译</div>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 6, marginBottom: 10 }}>
                <div style={{ display: 'flex', gap: 6 }}>
                  <input className="input" style={{ flex: 1 }} placeholder="原词" value={glSrc} onChange={(e) => setGlSrc(e.target.value)} />
                  <input className="input" style={{ flex: 1 }} placeholder="指定译文" value={glTgt} onChange={(e) => setGlTgt(e.target.value)} />
                </div>
                <div style={{ display: 'flex', gap: 6 }}>
                  <select className="select" style={{ flex: 1 }} value={glDir} onChange={(e) => setGlDir(e.target.value as 'zh-en' | 'en-zh')}>
                    <option value="zh-en">中 → 英</option>
                    <option value="en-zh">英 → 中</option>
                  </select>
                  <button
                    className="btn btn-sm btn-primary"
                    onClick={() => {
                      if (glSrc.trim() && glTgt.trim()) {
                        const [s, t] = glDir.split('-');
                        void onAddGlossary(glSrc.trim(), glTgt.trim(), s, t).then(() => {
                          setGlSrc('');
                          setGlTgt('');
                        });
                      }
                    }}
                  >
                    添加
                  </button>
                </div>
              </div>
              {glossary.map((g) => (
                <div key={g.id} className="list-row" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span style={{ fontSize: 13 }}>
                    <strong>{g.source_term}</strong> → {g.target_term}
                  </span>
                  <button className="btn btn-subtle" onClick={() => void onDeleteGlossary(g.id)} title="删除">
                    <Trash2 size={13} />
                  </button>
                </div>
              ))}
              {glossary.length === 0 && <div style={{ fontSize: 13, color: 'var(--ink-muted)' }}>暂无条目</div>}
            </section>
          </div>
        )}

        {activeTab === 'revisions' && (
          <div>
            {revisions.length === 0 ? (
              <p style={{ fontSize: 13, color: 'var(--ink-muted)' }}>
                修改原文、译文或发言人后会记录在这里。
              </p>
            ) : (
              revisions.map((r) => (
                <div key={r.id} className="list-row">
                  <div style={{ display: 'flex', justifyContent: 'space-between', fontSize: 13, color: 'var(--ink-muted)' }}>
                    <strong>{FIELD_LABELS[r.field] || r.field}</strong>
                    <span>{new Date(r.created_at).toLocaleTimeString()}</span>
                  </div>
                  <div style={{ marginTop: 4, fontSize: 13, color: '#991b1b', textDecoration: 'line-through' }}>
                    {r.old_value || '(空)'}
                  </div>
                  <div style={{ marginTop: 2, fontSize: 13, color: 'var(--emerald)', fontWeight: 600 }}>
                    {r.new_value}
                  </div>
                </div>
              ))
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
