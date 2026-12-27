/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_MODESET_IFACE_EXPORTS_H
#define NV_RS_MODESET_IFACE_EXPORTS_H

#include <linux/types.h>

/* Records whether the last teardown/reset of `gpu_id` proved the GPU stopped writing to
 * parked modeset DMA buffers. False if the verdict table is full. */
bool nv_rs_modeset_dma_note_gpu_quiescence(u32 gpu_id, bool quiesced);

#endif
