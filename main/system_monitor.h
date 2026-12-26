#pragma once
#include <stdbool.h>
#include <stdint.h>

/* Call first thing in app_main: records free heap before the voice pipeline
 * allocates anything, so its footprint can be reported exactly. */
void sysmon_mark_baseline(void);

/* Print internal SRAM / PSRAM usage relative to the baseline. */
void sysmon_report_memory(const char *when);

/* Pipeline counters (called from the inference task). */
/* rms / floor in dBFS; speech = raw VAD decision (without hangover) */
void sysmon_count_chunk(bool nn_active, bool speech, float rms_dbfs, float floor_dbfs);
void sysmon_add_embedding_us(int32_t us, bool prime);
void sysmon_add_classifier_us(int32_t us);

/* Start the periodic CPU/RAM statistics task (CONFIG_VA_STATS_INTERVAL_S). */
void sysmon_start(void);
