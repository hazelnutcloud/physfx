/*
 * Strict C99 end-to-end harness exercising `include/physfx.h` linked against `libphysfx_ffi.a`.
 * Compiled with `-std=c99 -Wall -Wextra -Werror` during `cargo test -p physfx-ffi`.
 */

#include "physfx.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t fnv1a_f32_bits(const float *samples, size_t count) {
    uint64_t hash = UINT64_C(0xcbf29ce484222325);
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits = 0;
        memcpy(&bits, &samples[i], sizeof(bits));
        for (int b = 0; b < 4; ++b) {
            hash ^= (uint64_t)((bits >> (b * 8)) & 0xffu);
            hash *= UINT64_C(0x100000001b3);
        }
    }
    return hash;
}

static char *read_entire_file(const char *path, size_t *out_len) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "failed to open patch file: %s\n", path);
        return NULL;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        fclose(f);
        return NULL;
    }
    long sz = ftell(f);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    rewind(f);
    char *buf = (char *)malloc((size_t)sz + 1u);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    size_t n = fread(buf, 1u, (size_t)sz, f);
    fclose(f);
    if (n != (size_t)sz) {
        free(buf);
        return NULL;
    }
    buf[n] = '\0';
    *out_len = n;
    return buf;
}

int main(int argc, char **argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: c_harness <patch.physfx.json>\n");
        return 2;
    }

    if (physfx_abi_version() != PHYSFX_ABI_VERSION) {
        fprintf(stderr, "ABI version mismatch: %u\n", physfx_abi_version());
        return 1;
    }

    size_t patch_len = 0;
    char *patch_src = read_entire_file(argv[1], &patch_len);
    if (!patch_src) {
        return 1;
    }

    PhysfxCompileOptions opts = physfx_compile_options_default();
    PhysfxGraph *graph = NULL;
    int32_t rc = physfx_graph_create((const uint8_t *)patch_src, patch_len, &opts, &graph);
    free(patch_src);
    if (rc != PHYSFX_OK || !graph) {
        fprintf(stderr, "physfx_graph_create failed (%d): %s\n", rc, physfx_last_error_message());
        return 1;
    }

    uint32_t sr = physfx_graph_sample_rate(graph);
    uint32_t ch = physfx_graph_channels(graph);
    uint32_t pdc = physfx_graph_pdc_latency_samples(graph);
    if (sr != 48000u || ch != 2u || pdc == 0u) {
        fprintf(stderr, "unexpected metadata sr=%u ch=%u pdc=%u\n", sr, ch, pdc);
        physfx_graph_destroy(graph);
        return 1;
    }

    /* Verify macro introspection, node index, node param handle, and output introspection. */
    uint16_t punch_slot = 0;
    if (physfx_graph_macro_slot(graph, "cinematic_punch", &punch_slot) != PHYSFX_OK) {
        fprintf(stderr, "macro_slot failed: %s\n", physfx_last_error_message());
        physfx_graph_destroy(graph);
        return 1;
    }
    char name_buf[64];
    int32_t name_len = physfx_graph_macro_name(graph, punch_slot, name_buf, sizeof(name_buf));
    if (name_len <= 0 || strcmp(name_buf, "cinematic_punch") != 0) {
        fprintf(stderr, "macro_name mismatch: %s\n", name_buf);
        physfx_graph_destroy(graph);
        return 1;
    }

    uint32_t main_idx = 0, dry_idx = 0;
    if (physfx_graph_output_index(graph, "main", &main_idx) != PHYSFX_OK ||
        physfx_graph_output_index(graph, "dry", &dry_idx) != PHYSFX_OK) {
        fprintf(stderr, "output_index lookup failed\n");
        physfx_graph_destroy(graph);
        return 1;
    }

    /* Render 1024 stereo frames in 128-frame host callbacks. */
    const uint32_t total_frames = 1024u;
    float *pcm = (float *)calloc((size_t)total_frames * 2u, sizeof(float));
    if (!pcm) {
        physfx_graph_destroy(graph);
        return 1;
    }

    for (uint32_t offset = 0; offset < total_frames; offset += 128u) {
        rc = physfx_graph_render_interleaved(graph, pcm + ((size_t)offset * 2u), 2u, 128u);
        if (rc != PHYSFX_OK) {
            fprintf(stderr, "render_interleaved failed (%d): %s\n", rc, physfx_last_error_message());
            free(pcm);
            physfx_graph_destroy(graph);
            return 1;
        }
    }

    uint64_t hash1 = fnv1a_f32_bits(pcm, (size_t)total_frames * 2u);

    /* Reset and verify bit-identical re-render via process_block + read_output_interleaved. */
    if (physfx_graph_reset(graph) != PHYSFX_OK) {
        fprintf(stderr, "reset failed\n");
        free(pcm);
        physfx_graph_destroy(graph);
        return 1;
    }
    float *pcm2 = (float *)calloc((size_t)total_frames * 2u, sizeof(float));
    float dry_block[128];
    for (uint32_t offset = 0; offset < total_frames; offset += 64u) {
        if (physfx_graph_process_block(graph, 64u) != PHYSFX_OK ||
            physfx_graph_read_output_interleaved(graph, main_idx, pcm2 + ((size_t)offset * 2u), 2u, 64u) != PHYSFX_OK ||
            physfx_graph_read_output_interleaved(graph, dry_idx, dry_block, 2u, 64u) != PHYSFX_OK) {
            fprintf(stderr, "block/read failed: %s\n", physfx_last_error_message());
            free(pcm);
            free(pcm2);
            physfx_graph_destroy(graph);
            return 1;
        }
    }
    uint64_t hash2 = fnv1a_f32_bits(pcm2, (size_t)total_frames * 2u);
    if (hash1 != hash2) {
        fprintf(stderr, "reset determinism mismatch: %016llx != %016llx\n",
                (unsigned long long)hash1, (unsigned long long)hash2);
        free(pcm);
        free(pcm2);
        physfx_graph_destroy(graph);
        return 1;
    }

    /* Trigger a live event and mutate a macro on the audio path cleanly. */
    uint32_t blast_idx = 0;
    if (physfx_graph_node_index(graph, "muzzle_blast", &blast_idx) != PHYSFX_OK ||
        physfx_graph_macro_set(graph, punch_slot, 0.95) != PHYSFX_OK ||
        physfx_graph_trigger_event(graph, blast_idx, 16u, 0.9, 1u) != PHYSFX_OK ||
        physfx_graph_process_block(graph, 64u) != PHYSFX_OK) {
        fprintf(stderr, "live control test failed: %s\n", physfx_last_error_message());
        free(pcm);
        free(pcm2);
        physfx_graph_destroy(graph);
        return 1;
    }

    printf("HASH=%016llx PDC=%u SR=%u\n", (unsigned long long)hash1, pdc, sr);

    free(pcm);
    free(pcm2);
    physfx_graph_destroy(graph);
    return 0;
}
