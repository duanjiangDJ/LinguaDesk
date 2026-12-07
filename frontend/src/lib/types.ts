export type TextState = 'draft' | 'stable' | 'confirmed' | 'edited';
export type LockState = 'auto' | 'human_confirmed' | 'human_edited';
export type SpeakerState = 'confirmed' | 'pending' | 'overflow';

export interface Session {
  id: string;
  title: string;
  max_speakers: number;
  status: string;
  created_at: string;
}

export interface Speaker {
  id: string;
  session_id: string;
  label: string;
  display_name: string;
  state: SpeakerState;
  utterance_count: number;
  avg_confidence: number;
  color: string;
}

export interface PendingCandidate {
  id: string;
  translated_text: string;
  source: string;
  created_at: string;
}

export interface Segment {
  id: string;
  session_id: string;
  seq: number;
  start_ms: number;
  end_ms: number;
  speaker_id: string;
  speaker_name: string;
  speaker_state: SpeakerState;
  speaker_confidence: number;
  source_lang: string;
  target_lang: string;
  source_text: string;
  translated_text: string;
  text_state: TextState;
  lock_state: LockState;
  pending_candidate: PendingCandidate | null;
  translation_source: string;
  latency_ms: number;
  glossary_hits: string[];
  hotword_hits: string[];
  version: number;
  updated_at: string;
}

export interface HotwordEntry {
  id: string;
  phrase: string;
  boost: number;
  lang: string;
  created_at: string;
}

export interface GlossaryEntry {
  id: string;
  source_term: string;
  target_term: string;
  source_lang: string;
  target_lang: string;
  case_sensitive: boolean;
  created_at: string;
}

export interface TmEntry {
  id: string;
  source_text: string;
  target_text: string;
  source_lang: string;
  target_lang: string;
  origin: string;
  hit_count: number;
  created_at: string;
}

export interface RevisionRecord {
  id: string;
  session_id: string;
  segment_id: string;
  field: string;
  old_value: string;
  new_value: string;
  speaker_id: string | null;
  source_lang: string | null;
  target_lang: string | null;
  promoted_to: string | null;
  created_at: string;
}

export interface MetricsTick {
  vad_active: boolean;
  rtf: number;
  e2e_ms: number;
  tm_hit_rate: number;
  active_speakers: number;
}

export interface ModelLoadStep {
  id: string;
  label: string;
  device: string;
  status: 'pending' | 'loading' | 'done' | 'skipped' | 'error';
  ms: number;
}

export interface ModelLoadStatus {
  ready: boolean;
  stage: 'starting' | 'loading' | 'ready' | 'error';
  progress: number;
  current_model: string;
  elapsed_s: number;
  error?: string;
  steps: ModelLoadStep[];
}

export interface HealthInfo {
  status: string;
  hardware?: Record<string, unknown>;
  models?: Record<string, unknown>;
  engine_tier?: string;
  model_load?: ModelLoadStatus;
  optimizations?: string[];
}

export interface BenchmarkReport {
  generated_at?: string;
  env_fingerprint?: Record<string, unknown>;
  engine_tier?: string;
  quality_available?: boolean;
  summary?: Record<string, unknown>;
  stages?: Array<{
    stage: string;
    metric: string;
    baseline: number;
    optimized: number;
    unit: string;
    improvement: string;
    notes?: string;
  }>;
  caveats?: string[];
}
