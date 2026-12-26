/*
 * speech_embedding - openWakeWord's shared feature extractor.
 *
 * Keeps a ring of log-mel frames and, per 80 ms chunk, turns the latest 76
 * frames into one 96-dim embedding with embedding_model_int8.tflite.
 * Both the "Hello ESP" model (stage 1) and the command model (stage 2) are
 * small classifiers over the last 16 embeddings, so this expensive network
 * is computed once and shared.
 */
#pragma once
#include <stdbool.h>
#include <stdint.h>
#include "esp_err.h"
#include "audio_preprocessing.h"

#define EMB_DIM          96
#define EMB_WINDOW       16      /* embeddings per classifier input (1.975 s of audio) */
#define EMB_MEL_FRAMES   76      /* mel frames per embedding (775 ms) */

esp_err_t emb_init(void);

/* Append one chunk (8 frames) of log-mel features; returns its chunk index. */
uint32_t  emb_push_mel_chunk(const float mel[MEL_FRAMES_PER_CHUNK][MEL_BINS]);

/* True if the mel frames needed for chunk `c` are still in the ring. */
bool      emb_can_compute(uint32_t c);

/* Run the embedding network for chunk `c` and store the result in the
 * history. Returns the inference time in microseconds (or <0 on error). */
int32_t   emb_compute(uint32_t c);
bool      emb_last_was_prime(void);   /* last emb_compute() had to recompute a whole window */

/* Use the embedding of chunk `c` (already computed) as background. */
void      emb_set_background_from(uint32_t c);
bool      emb_has_background(void);

/* Build a [EMB_WINDOW][EMB_DIM] classifier input ending at chunk `last`.
 * Chunks < `first_valid`, or never computed, are replaced by the background
 * embedding. */
void      emb_build_window(uint32_t last, uint32_t first_valid, float out[EMB_WINDOW][EMB_DIM]);

size_t    emb_ram_bytes(void);         /* rings + arena, for the RAM report */
