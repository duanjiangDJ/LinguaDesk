# Streaming evaluation v2 · v2_gtcrn_hymt18b

Run status **completed**. Quality gate **pass**.

Manifest clips **10**. Bilingual references **10**.

| Stage | Engine | Kind |
| --- | --- | --- |
| vad | silero-vad-onnx | native |
| asr | two-pass-asr-sensevoice | native |
| nmt | dual-tier(opus-ct2-int8+hy-mt1.5-1.8b-int4-ov@CPU) | native |
| frontend | AcousticFrontend | unknown |
| gtcrn | sherpa-onnx-gtcrn-offline | native |

## Speech and translation

| Condition / slice | Clips | Strict CER % | ITN CER % | WER % | MER % | Speech recall % | Content recall % | chrF2 | BLEU-4 | Completeness | Glossary % |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| clean | 10 | 2.49 | 1.00 | 8.79 | N/A | 100 | 93.43 | 42.46 | 25.36 | 0.95 | N/A |
| clean · by_language: en | 4 | N/A | N/A | 8.79 | N/A | 100 | 89.92 | 16.95 | 14.89 | 0.93 | N/A |
| clean · by_language: zh | 6 | 2.49 | 1.00 | N/A | N/A | 100 | 95.77 | 59.46 | 32.34 | 0.96 | N/A |
| clean · by_domain: en_literary_clean | 1 | N/A | N/A | 0.00 | N/A | 100 | 100.00 | 12.34 | 7.52 | 1.00 | N/A |
| clean · by_domain: en_long_form | 1 | N/A | N/A | 8.51 | N/A | 100 | 93.62 | 36.21 | 40.20 | 1.00 | N/A |
| clean · by_domain: en_narrative | 1 | N/A | N/A | 6.67 | N/A | 100 | 93.33 | 9.07 | 4.46 | 1.00 | N/A |
| clean · by_domain: en_narrowband_8khz | 1 | N/A | N/A | 27.27 | N/A | 100 | 72.73 | 10.18 | 7.41 | 0.70 | N/A |
| clean · by_domain: zh_formal_entities | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 82.39 | 43.77 | 0.95 | N/A |
| clean · by_domain: zh_literary_prose | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 55.86 | 14.48 | 1.00 | N/A |
| clean · by_domain: zh_news_essay | 1 | 10.00 | 6.67 | N/A | N/A | 100 | 90.00 | 35.70 | 6.87 | 1.00 | N/A |
| clean · by_domain: zh_numbers_itn | 1 | 15.38 | 0.00 | N/A | N/A | 100 | 84.62 | 69.09 | 75.33 | 0.82 | N/A |
| clean · by_domain: zh_speech_long_form | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 63.60 | 33.13 | 1.00 | N/A |
| clean · by_domain: zh_tech_meeting | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 50.13 | 20.45 | 1.00 | N/A |
| snr_15db | 10 | 9.45 | 7.96 | 7.69 | N/A | 100 | 92.26 | 40.83 | 24.85 | 0.98 | N/A |
| snr_15db · by_language: en | 4 | N/A | N/A | 7.69 | N/A | 100 | 90.45 | 16.71 | 14.08 | 0.95 | N/A |
| snr_15db · by_language: zh | 6 | 9.45 | 7.96 | N/A | N/A | 100 | 93.46 | 56.91 | 32.02 | 0.99 | N/A |
| snr_15db · by_domain: en_literary_clean | 1 | N/A | N/A | 0.00 | N/A | 100 | 100.00 | 12.34 | 7.52 | 1.00 | N/A |
| snr_15db · by_domain: en_long_form | 1 | N/A | N/A | 6.38 | N/A | 100 | 95.74 | 29.04 | 31.16 | 1.00 | N/A |
| snr_15db · by_domain: en_narrative | 1 | N/A | N/A | 6.67 | N/A | 100 | 93.33 | 9.07 | 4.46 | 1.00 | N/A |
| snr_15db · by_domain: en_narrowband_8khz | 1 | N/A | N/A | 27.27 | N/A | 100 | 72.73 | 16.38 | 13.18 | 0.81 | N/A |
| snr_15db · by_domain: zh_formal_entities | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 82.39 | 43.77 | 0.95 | N/A |
| snr_15db · by_domain: zh_literary_prose | 1 | 8.00 | 8.00 | N/A | N/A | 100 | 100.00 | 58.52 | 18.83 | 1.00 | N/A |
| snr_15db · by_domain: zh_news_essay | 1 | 23.33 | 20.00 | N/A | N/A | 100 | 90.00 | 39.26 | 6.79 | 1.00 | N/A |
| snr_15db · by_domain: zh_numbers_itn | 1 | 30.77 | 15.38 | N/A | N/A | 100 | 76.92 | 52.60 | 77.60 | 1.00 | N/A |
| snr_15db · by_domain: zh_speech_long_form | 1 | 6.15 | 6.15 | N/A | N/A | 100 | 93.85 | 58.57 | 24.71 | 1.00 | N/A |
| snr_15db · by_domain: zh_tech_meeting | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 50.13 | 20.45 | 1.00 | N/A |
| snr_15db · by_noise_profile: background_music | 3 | 4.49 | 4.49 | 0.00 | N/A | 100 | 97.95 | 51.10 | 25.33 | 0.98 | N/A |
| snr_15db · by_noise_profile: hvac_pink_noise | 3 | 5.80 | 5.80 | 6.38 | N/A | 100 | 98.58 | 45.90 | 23.48 | 1.00 | N/A |
| snr_15db · by_noise_profile: combined_laptop_noise | 2 | 23.33 | 20.00 | 6.67 | N/A | 100 | 91.67 | 24.16 | 5.62 | 1.00 | N/A |
| snr_15db · by_noise_profile: distant_babble | 2 | 30.77 | 15.38 | 27.27 | N/A | 100 | 74.83 | 34.49 | 45.39 | 0.91 | N/A |
| snr_8db | 10 | 9.45 | 8.46 | 10.99 | N/A | 100 | 90.93 | 43.03 | 24.71 | 1.00 | N/A |
| snr_8db · by_language: en | 4 | N/A | N/A | 10.99 | N/A | 100 | 88.78 | 23.96 | 19.22 | 1.00 | N/A |
| snr_8db · by_language: zh | 6 | 9.45 | 8.46 | N/A | N/A | 100 | 92.36 | 55.75 | 28.38 | 0.99 | N/A |
| snr_8db · by_domain: en_literary_clean | 1 | N/A | N/A | 0.00 | N/A | 100 | 100.00 | 12.34 | 7.52 | 1.00 | N/A |
| snr_8db · by_domain: en_long_form | 1 | N/A | N/A | 6.38 | N/A | 100 | 95.74 | 39.51 | 32.82 | 1.00 | N/A |
| snr_8db · by_domain: en_narrative | 1 | N/A | N/A | 26.67 | N/A | 100 | 86.67 | 14.94 | 9.56 | 1.00 | N/A |
| snr_8db · by_domain: en_narrowband_8khz | 1 | N/A | N/A | 27.27 | N/A | 100 | 72.73 | 29.04 | 26.98 | 1.00 | N/A |
| snr_8db · by_domain: zh_formal_entities | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 82.39 | 43.77 | 0.95 | N/A |
| snr_8db · by_domain: zh_literary_prose | 1 | 10.00 | 10.00 | N/A | N/A | 100 | 98.00 | 54.36 | 11.45 | 1.00 | N/A |
| snr_8db · by_domain: zh_news_essay | 1 | 10.00 | 6.67 | N/A | N/A | 100 | 90.00 | 40.66 | 8.93 | 1.00 | N/A |
| snr_8db · by_domain: zh_numbers_itn | 1 | 30.77 | 23.08 | N/A | N/A | 100 | 76.92 | 51.37 | 64.75 | 1.00 | N/A |
| snr_8db · by_domain: zh_speech_long_form | 1 | 10.77 | 10.77 | N/A | N/A | 100 | 89.23 | 55.57 | 20.89 | 1.00 | N/A |
| snr_8db · by_domain: zh_tech_meeting | 1 | 0.00 | 0.00 | N/A | N/A | 100 | 100.00 | 50.13 | 20.45 | 1.00 | N/A |
| snr_8db · by_noise_profile: background_music | 3 | 7.87 | 7.87 | 0.00 | N/A | 100 | 96.41 | 50.10 | 24.06 | 0.98 | N/A |
| snr_8db · by_noise_profile: hvac_pink_noise | 3 | 7.25 | 7.25 | 6.38 | N/A | 100 | 97.91 | 48.00 | 21.57 | 1.00 | N/A |
| snr_8db · by_noise_profile: combined_laptop_noise | 2 | 10.00 | 6.67 | 26.67 | N/A | 100 | 88.33 | 27.80 | 9.25 | 1.00 | N/A |
| snr_8db · by_noise_profile: distant_babble | 2 | 30.77 | 23.08 | 27.27 | N/A | 100 | 74.83 | 40.20 | 45.87 | 1.00 | N/A |
| snr_3db | 10 | 11.44 | 10.45 | 16.48 | N/A | 100 | 86.69 | 40.42 | 22.64 | 0.97 | N/A |
| snr_3db · by_language: en | 4 | N/A | N/A | 16.48 | N/A | 100 | 83.25 | 17.42 | 16.66 | 0.99 | N/A |
| snr_3db · by_language: zh | 6 | 11.44 | 10.45 | N/A | N/A | 100 | 88.98 | 55.75 | 26.63 | 0.96 | N/A |
| snr_3db · by_domain: en_literary_clean | 1 | N/A | N/A | 0.00 | N/A | 100 | 100.00 | 12.34 | 7.52 | 1.00 | N/A |
| snr_3db · by_domain: en_long_form | 1 | N/A | N/A | 12.77 | N/A | 100 | 89.36 | 28.64 | 31.79 | 1.00 | N/A |
| snr_3db · by_domain: en_narrative | 1 | N/A | N/A | 33.33 | N/A | 100 | 80.00 | 17.38 | 17.10 | 1.00 | N/A |
| snr_3db · by_domain: en_narrowband_8khz | 1 | N/A | N/A | 36.36 | N/A | 100 | 63.64 | 11.31 | 10.23 | 0.96 | N/A |
| snr_3db · by_domain: zh_formal_entities | 1 | 8.33 | 8.33 | N/A | N/A | 100 | 91.67 | 76.37 | 41.66 | 0.95 | N/A |
| snr_3db · by_domain: zh_literary_prose | 1 | 8.00 | 8.00 | N/A | N/A | 100 | 92.00 | 53.37 | 21.16 | 1.00 | N/A |
| snr_3db · by_domain: zh_news_essay | 1 | 10.00 | 6.67 | N/A | N/A | 100 | 90.00 | 38.69 | 8.67 | 1.00 | N/A |
| snr_3db · by_domain: zh_numbers_itn | 1 | 23.08 | 15.38 | N/A | N/A | 100 | 84.62 | 56.49 | 53.36 | 0.82 | N/A |
| snr_3db · by_domain: zh_speech_long_form | 1 | 13.85 | 13.85 | N/A | N/A | 100 | 86.15 | 51.61 | 12.21 | 1.00 | N/A |
| snr_3db · by_domain: zh_tech_meeting | 1 | 10.53 | 10.53 | N/A | N/A | 100 | 89.47 | 57.98 | 22.72 | 1.00 | N/A |
| snr_3db · by_noise_profile: background_music | 3 | 12.36 | 12.36 | 0.00 | N/A | 100 | 92.61 | 46.77 | 20.46 | 0.98 | N/A |
| snr_3db · by_noise_profile: hvac_pink_noise | 3 | 8.70 | 8.70 | 12.77 | N/A | 100 | 90.28 | 46.66 | 25.22 | 1.00 | N/A |
| snr_3db · by_noise_profile: combined_laptop_noise | 2 | 10.00 | 6.67 | 33.33 | N/A | 100 | 85.00 | 28.04 | 12.89 | 1.00 | N/A |
| snr_3db · by_noise_profile: distant_babble | 2 | 23.08 | 15.38 | 36.36 | N/A | 100 | 74.13 | 33.90 | 31.80 | 0.89 | N/A |

## NMT on reference transcripts

| Clips | chrF2 | BLEU-4 | Completeness | Glossary % |
| --- | --- | --- | --- | --- |
| 10 | 48.38 | 34.66 | 0.97 | N/A |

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
| clean_content_recall_pct | 93.43 | >= 60 | pass |
| snr_3db_speech_recall_pct | 100 | >= 75 | pass |
| snr_3db_content_recall_pct | 86.69 | >= 40 | pass |
| speech_recall_drop_pp | 0 | <= 20 | pass |
| paired_clean_detections_lost_pct | 0.00 | <= 20 | pass |
| by_language.en.clean_recall_pct | 100 | >= 80 | pass |
| by_language.en.snr_3db_recall_pct | 100 | >= 65 | pass |
| by_language.en.snr_3db_content_recall_pct | 83.25 | >= 35 | pass |
| by_language.zh.clean_recall_pct | 100 | >= 80 | pass |
| by_language.zh.snr_3db_recall_pct | 100 | >= 65 | pass |
| by_language.zh.snr_3db_content_recall_pct | 88.98 | >= 35 | pass |

## Operator microbenchmarks

| Operator | Status | Baseline ms | Optimized ms | Speedup × | Reason |
| --- | --- | --- | --- | --- | --- |
| circular_audio_ring_buffer | ok | 1325.96 | 4.37 | 303.53 | N/A |
| aho_corasick_matcher | ok | 14.66 | 0.98 | 14.91 | N/A |
| vectorized_speaker_clustering | ok | 23.89 | 0.74 | 32.10 | N/A |
| zero_alloc_dsp_frontend | ok | 24.83 | 8.38 | 2.96 | N/A |
| tm_exact_vs_native_nmt | ok | 42.46 | 0.03 | 1396.58 | N/A |

Independent glossary probe compliance **75.00%**.

Operator rows compare median warmed workloads. JSON includes repeat ranges and verified output equivalence.
