# Streaming evaluation v2 · v2_opus_nogtcrn

Run status **completed**. Quality gate **pass**.

Manifest clips **10**. Bilingual references **10**.

| Stage | Engine | Kind |
| --- | --- | --- |
| vad | silero-vad-onnx | native |
| asr | two-pass-asr-sensevoice | native |
| nmt | opus-mt-ct2-int8 | native |
| frontend | AcousticFrontend | unknown |

## Speech and translation

| Condition / slice | Clips | Strict CER % | ITN CER % | WER % | MER % | Speech recall % | Content recall % | chrF2 | BLEU-4 | Completeness | Glossary % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 10 | 2.49 | 1.00 | 7.69 | N/A | 100 | 94.34 | 36.32 | 25.63 | 0.91 | N/A |
| clean · by_language: en | 4 | N/A | N/A | 7.69 | N/A | 100 | 92.19 | 15.94 | 16.74 | 0.87 | N/A |
| clean · by_language: zh | 6 | 2.49 | 1.00 | N/A | N/A | 100 | 95.77 | 49.90 | 31.56 | 0.93 | N/A |
| clean · by_domain: en_literary_clean | 1 | N/A | N/A | 0.00 | N/A | 100 | 100.00 | 13.53 | 9.85 | 0.88 | N/A |
| clean · by_domain: en_long_form | 1 | N/A | N/A | 8.51 | N/A | 100 | 93.62 | 23.78 | 25.39 | 1.00 | N/A |
| clean · by_domain: en_narrative | 1 | N/A | N/A | 6.67 | N/A | 100 | 93.33 | 15.45 | 21.34 | 0.94 | N/A |
| clean · by_domain: en_narrowband_8khz | 1 | N/A | N/A | 18.18 | N/A | 100 | 81.82 | 10.99 | 10.39 | 0.67 | N/A |
| clean · by_domain: zh_formal_entities | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 49.54 | 16.13 | 0.95 | N/A |
| clean · by_domain: zh_literary_prose | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 48.74 | 13.69 | 1.00 | N/A |
| clean · by_domain: zh_news_essay | 1 | 10.00 | 6.67 | N/A | N/A | 100 | 90.00 | 28.75 | 4.93 | 0.88 | N/A |
| clean · by_domain: zh_numbers_itn | 1 | 15.38 | 0.00 | N/A | N/A | 100 | 84.62 | 57.14 | 78.21 | 0.82 | N/A |
| clean · by_domain: zh_speech_long_form | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 58.25 | 33.90 | 1.00 | N/A |
| clean · by_domain: zh_tech_meeting | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 56.99 | 42.48 | 0.92 | N/A |
| snr_15db | 10 | 5.97 | 4.48 | 6.59 | N/A | 100 | 93.69 | 38.16 | 27.31 | 0.96 | N/A |
| snr_15db · by_language: en | 4 | N/A | N/A | 6.59 | N/A | 100 | 93.26 | 16.25 | 17.51 | 0.97 | N/A |
| snr_15db · by_language: zh | 6 | 5.97 | 4.48 | N/A | N/A | 100 | 93.97 | 52.76 | 33.84 | 0.95 | N/A |
| snr_15db · by_domain: en_literary_clean | 1 | N/A | N/A | 0.00 | N/A | 100 | 100.00 | 13.53 | 9.85 | 0.88 | N/A |
| snr_15db · by_domain: en_long_form | 1 | N/A | N/A | 4.26 | N/A | 100 | 97.87 | 24.68 | 28.39 | 1.00 | N/A |
| snr_15db · by_domain: en_narrative | 1 | N/A | N/A | 13.33 | N/A | 100 | 93.33 | 15.27 | 21.26 | 1.00 | N/A |
| snr_15db · by_domain: en_narrowband_8khz | 1 | N/A | N/A | 18.18 | N/A | 100 | 81.82 | 11.53 | 10.56 | 1.00 | N/A |
| snr_15db · by_domain: zh_formal_entities | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 49.54 | 16.13 | 0.95 | N/A |
| snr_15db · by_domain: zh_literary_prose | 1 | 8.00 | 8.00 | N/A | N/A | 100 | 100.00 | 47.97 | 13.93 | 0.98 | N/A |
| snr_15db · by_domain: zh_news_essay | 1 | 10.00 | 6.67 | N/A | N/A | 100 | 90.00 | 28.75 | 4.93 | 0.88 | N/A |
| snr_15db · by_domain: zh_numbers_itn | 1 | 23.08 | 7.69 | N/A | N/A | 100 | 76.92 | 78.61 | 92.54 | 1.00 | N/A |
| snr_15db · by_domain: zh_speech_long_form | 1 | 3.08 | 3.08 | N/A | N/A | 100 | 96.92 | 54.69 | 33.01 | 0.98 | N/A |
| snr_15db · by_domain: zh_tech_meeting | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 56.99 | 42.48 | 0.92 | N/A |
| snr_15db · by_noise_profile: background_music | 3 | 2.25 | 2.25 | 0.00 | N/A | 100 | 98.97 | 39.26 | 19.66 | 0.94 | N/A |
| snr_15db · by_noise_profile: hvac_pink_noise | 3 | 5.80 | 5.80 | 4.26 | N/A | 100 | 99.29 | 43.21 | 28.27 | 0.96 | N/A |
| snr_15db · by_noise_profile: combined_laptop_noise | 2 | 10.00 | 6.67 | 13.33 | N/A | 100 | 91.67 | 22.01 | 13.09 | 0.94 | N/A |
| snr_15db · by_noise_profile: distant_babble | 2 | 23.08 | 7.69 | 18.18 | N/A | 100 | 79.37 | 45.07 | 51.55 | 1.00 | N/A |
| snr_8db | 10 | 7.46 | 5.97 | 14.29 | N/A | 100 | 88.20 | 34.51 | 23.99 | 0.95 | N/A |
| snr_8db · by_language: en | 4 | N/A | N/A | 14.29 | N/A | 100 | 82.57 | 11.95 | 12.83 | 0.94 | N/A |
| snr_8db · by_language: zh | 6 | 7.46 | 5.97 | N/A | N/A | 100 | 91.95 | 49.55 | 31.43 | 0.95 | N/A |
| snr_8db · by_domain: en_literary_clean | 1 | N/A | N/A | 0.00 | N/A | 100 | 100.00 | 13.53 | 9.85 | 0.88 | N/A |
| snr_8db · by_domain: en_long_form | 1 | N/A | N/A | 6.38 | N/A | 100 | 95.74 | 24.86 | 30.16 | 1.00 | N/A |
| snr_8db · by_domain: en_narrative | 1 | N/A | N/A | 33.33 | N/A | 100 | 80.00 | 5.31 | 7.65 | 1.00 | N/A |
| snr_8db · by_domain: en_narrowband_8khz | 1 | N/A | N/A | 45.45 | N/A | 100 | 54.55 | 4.09 | 3.66 | 0.89 | N/A |
| snr_8db · by_domain: zh_formal_entities | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 49.54 | 16.13 | 0.95 | N/A |
| snr_8db · by_domain: zh_literary_prose | 1 | 6.00 | 6.00 | N/A | N/A | 100 | 94.00 | 40.68 | 14.26 | 1.00 | N/A |
| snr_8db · by_domain: zh_news_essay | 1 | 10.00 | 6.67 | N/A | N/A | 100 | 90.00 | 28.75 | 4.93 | 0.88 | N/A |
| snr_8db · by_domain: zh_numbers_itn | 1 | 23.08 | 7.69 | N/A | N/A | 100 | 76.92 | 78.61 | 92.54 | 1.00 | N/A |
| snr_8db · by_domain: zh_speech_long_form | 1 | 9.23 | 9.23 | N/A | N/A | 100 | 90.77 | 42.73 | 18.21 | 0.93 | N/A |
| snr_8db · by_domain: zh_tech_meeting | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 56.99 | 42.48 | 0.92 | N/A |
| snr_8db · by_noise_profile: background_music | 3 | 6.74 | 6.74 | 0.00 | N/A | 100 | 96.92 | 35.27 | 14.73 | 0.92 | N/A |
| snr_8db · by_noise_profile: hvac_pink_noise | 3 | 4.35 | 4.35 | 6.38 | N/A | 100 | 96.58 | 40.84 | 28.97 | 0.97 | N/A |
| snr_8db · by_noise_profile: combined_laptop_noise | 2 | 10.00 | 6.67 | 33.33 | N/A | 100 | 85.00 | 17.03 | 6.29 | 0.94 | N/A |
| snr_8db · by_noise_profile: distant_babble | 2 | 23.08 | 7.69 | 45.45 | N/A | 100 | 65.73 | 41.35 | 48.10 | 0.94 | N/A |
| snr_3db | 10 | 8.46 | 6.97 | 15.38 | N/A | 100 | 87.57 | 33.01 | 22.31 | 0.92 | N/A |
| snr_3db · by_language: en | 4 | N/A | N/A | 15.38 | N/A | 100 | 82.04 | 12.46 | 11.75 | 0.92 | N/A |
| snr_3db · by_language: zh | 6 | 8.46 | 6.97 | N/A | N/A | 100 | 91.26 | 46.70 | 29.35 | 0.92 | N/A |
| snr_3db · by_domain: en_literary_clean | 1 | N/A | N/A | 0.00 | N/A | 100 | 100.00 | 13.53 | 9.85 | 0.88 | N/A |
| snr_3db · by_domain: en_long_form | 1 | N/A | N/A | 8.51 | N/A | 100 | 93.62 | 24.58 | 24.80 | 1.00 | N/A |
| snr_3db · by_domain: en_narrative | 1 | N/A | N/A | 33.33 | N/A | 100 | 80.00 | 5.31 | 7.65 | 1.00 | N/A |
| snr_3db · by_domain: en_narrowband_8khz | 1 | N/A | N/A | 45.45 | N/A | 100 | 54.55 | 6.43 | 4.70 | 0.81 | N/A |
| snr_3db · by_domain: zh_formal_entities | 1 | 8.33 | 8.33 | N/A | N/A | 100 | 91.67 | 48.27 | 16.13 | 0.95 | N/A |
| snr_3db · by_domain: zh_literary_prose | 1 | 6.00 | 6.00 | N/A | N/A | 100 | 94.00 | 40.68 | 12.99 | 1.00 | N/A |
| snr_3db · by_domain: zh_news_essay | 1 | 6.67 | 3.33 | N/A | N/A | 100 | 93.33 | 27.97 | 4.93 | 0.88 | N/A |
| snr_3db · by_domain: zh_numbers_itn | 1 | 15.38 | 0.00 | N/A | N/A | 100 | 84.62 | 57.14 | 78.21 | 0.82 | N/A |
| snr_3db · by_domain: zh_speech_long_form | 1 | 10.77 | 10.77 | N/A | N/A | 100 | 89.23 | 42.73 | 18.21 | 0.93 | N/A |
| snr_3db · by_domain: zh_tech_meeting | 1 | 5.26 | 5.26 | N/A | N/A | 100 | 94.74 | 63.42 | 45.65 | 0.92 | N/A |
| snr_3db · by_noise_profile: background_music | 3 | 10.11 | 10.11 | 0.00 | N/A | 100 | 93.63 | 34.84 | 14.73 | 0.92 | N/A |
| snr_3db · by_noise_profile: hvac_pink_noise | 3 | 5.80 | 5.80 | 8.51 | N/A | 100 | 94.12 | 42.89 | 27.81 | 0.97 | N/A |
| snr_3db · by_noise_profile: combined_laptop_noise | 2 | 6.67 | 3.33 | 33.33 | N/A | 100 | 86.67 | 16.64 | 6.29 | 0.94 | N/A |
| snr_3db · by_noise_profile: distant_babble | 2 | 15.38 | 0.00 | 45.45 | N/A | 100 | 69.58 | 31.78 | 41.45 | 0.82 | N/A |

## NMT on reference transcripts

| Clips | chrF2 | BLEU-4 | Completeness | Glossary % |
| --- | --- | --- | --- | --- |
| 10 | 27.19 | 15.81 | 0.74 | N/A |

## Pure noise

NRR **100.00%**. False triggers/min **0.00**. Stable hallucinated chars/min **0.00**.

| Scenario | Seconds | Triggers | Stable characters | Draft captions | Attenuation dB |
| --- | --- | --- | --- | --- | --- |
| quiet_room_hiss | 4.00 | 0 | 0 | 0 | 3.29 |
| laptop_fan_ac_hum | 4.00 | 0 | 0 | 0 | 12.55 |
| keyboard_typing | 4.00 | 0 | 0 | 0 | 0.48 |
| desk_thumps | 4.00 | 0 | 0 | 0 | 9.29 |
| hvac_pink_noise | 4.00 | 0 | 0 | 0 | 4.78 |
| combined_laptop_noise | 4.00 | 0 | 0 | 0 | 5.56 |
| distant_babble | 4.00 | 0 | 0 | 0 | 1.83 |
| background_music | 4.00 | 0 | 0 | 0 | 4.90 |
| cough_impulse | 4.00 | 0 | 0 | 0 | 0.78 |
| mouse_and_door_slam | 4.00 | 0 | 0 | 0 | 3.47 |

## Quality gate

| Check | Value | Criterion | Status |
| --- | --- | --- | --- |
| native_asr | 1 | >= 1 | pass |
| dataset_complete | 1 | >= 1 | pass |
| noise_rejection_pct | 100.00 | >= 80 | pass |
| false_triggers_per_min | 0.00 | <= 3 | pass |
| hallucinated_chars_per_min | 0.00 | <= 0 | pass |
| clean_speech_recall_pct | 100 | >= 90 | pass |
| clean_content_recall_pct | 94.34 | >= 60 | pass |
| snr_3db_speech_recall_pct | 100 | >= 75 | pass |
| snr_3db_content_recall_pct | 87.57 | >= 40 | pass |
| speech_recall_drop_pp | 0 | <= 20 | pass |
| paired_clean_detections_lost_pct | 0.00 | <= 20 | pass |
| by_language.en.clean_recall_pct | 100 | >= 80 | pass |
| by_language.en.snr_3db_recall_pct | 100 | >= 65 | pass |
| by_language.en.snr_3db_content_recall_pct | 82.04 | >= 35 | pass |
| by_language.zh.clean_recall_pct | 100 | >= 80 | pass |
| by_language.zh.snr_3db_recall_pct | 100 | >= 65 | pass |
| by_language.zh.snr_3db_content_recall_pct | 91.26 | >= 35 | pass |

## Operator microbenchmarks

| Operator | Status | Baseline ms | Optimized ms | Speedup × | Reason |
| --- | --- | --- | --- | --- | --- |
| circular_audio_ring_buffer | ok | 1609.32 | 3.17 | 507.06 | N/A |
| aho_corasick_matcher | ok | 6.69 | 0.31 | 21.67 | N/A |
| vectorized_speaker_clustering | ok | 12.52 | 0.40 | 31.10 | N/A |
| zero_alloc_dsp_frontend | ok | 16.06 | 3.19 | 5.03 | N/A |
| tm_exact_vs_native_nmt | ok | 47.31 | 0.03 | 1571.81 | N/A |

Independent glossary probe compliance **100.00%**.

Operator rows compare median warmed workloads. JSON includes repeat ranges and verified output equivalence.
