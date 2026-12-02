# Copyright 2026 Cursor Research
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Derived from Mixture-of-Kittens (https://github.com/cursor/mixture-of-kittens, commit 22fc95ae);
# ported to CuTe DSL and modified by NVIDIA.

"""The routed MXFP8 SwiGLU backward.

With a BF16 Gate / Up context it runs in the routed Down dgrad epilogue (``store_acc_dswiglu``, see the notes
before it): dH never leaves the kernel.

With a ``gate_up_context="mxfp8"`` forward it is a task of 128 x 128 tiles: ``compute_e4m3_context`` takes one
thread's 64 elements (the tile's 256 threads take two per row, ``thread % 128`` the row, ``thread / 128`` the half,
each two 32-element blocks whose column rotation is fixed by the row, so each thread reads and overwrites only its
own words), dequantizes the e4m3 Gate / Up tiles (128 B rows) with their scale tiles and writes the e4m3 outputs
back in place; ``transpose`` quantizes the transposed d_gate / d_up, one ``quantize_tile`` call per warpgroup.  The
caller owns the block syncs, the scale and transposed stores and the proxy fence before the readiness release.

Private device module of the MXFP8 backward.
"""

import cutlass
import cutlass.cute as cute
from cutlass import Float32, Int32, Int64, Uint16, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from ._bwd_device_helpers import _counter_wait_gpu, named_barrier_sync_unaligned
from ._comm_stream import _fence_proxy_async_global
from ._mxfp8_bwd_math import glu_backward, router_partial, router_partial_unscaled
from ._mxfp8_quant import (
    BLOCK_ELEMENTS,
    PAIRS_PER_BLOCK,
    PAYLOAD_WORDS,
    QUANT_TILE,
    _abs_max_xorsign_bf16x2,
    _amax_float,
    _ldmatrix_x4_trans,
    _store_shared_v4_words,
    cvt_bf16x2,
    dequantize_block,
    quantize_pairs,
    quantize_tile,
)
from ._persistent_mxfp8_fwd_mega import _encode_words, _store_global_u8, _store_global_v8

FP8_TILE_BYTES = QUANT_TILE * QUANT_TILE
BF16_TILE_BYTES = 2 * FP8_TILE_BYTES
SF_TILE_BYTES = 512


@cute.jit
def compute_e4m3_context(d_hidden: cute.Pointer, gate: cute.Pointer, up: cute.Pointer, gate_scales: cute.Pointer,
                         up_scales: cute.Pointer, d_up_staging: cute.Pointer, thread: Int32, inverse_weight: Float32,
                         limit: Float32, clamped: cutlass.Constexpr[bool], situ: cutlass.Constexpr[bool] = False,
                         situ_beta1=None, situ_beta2=None) -> Float32:
    """``gate_up_context="mxfp8"``: ``gate`` / ``up`` are e4m3 tiles (128 B rows) with their
    512 B scale tiles, dequantized here; the e4m3 d_gate / d_up go back over gate / up, the scale bytes over
    the input scale tiles, BF16 d_gate over d_hidden and BF16 d_up over ``d_up_staging`` (the transposed
    quantization's inputs).  One thread's 64 elements of the tile; returns its router-weight partial.
    ``situ_beta1`` / ``situ_beta2``: Float32 with ``situ``, None (unread) otherwise.

    Row ``r = thread % 128`` holds blocks ``2p`` and ``2p + 1`` for ``p = ((r >> 1) & 1) ^ half``,
    the ``j``-th of them block ``2p + ((r + j) & 1)``; word ``k`` of a block sits at column
    ``block * 32 + ((r / 4 + k) % 8) * 4``.
    """
    row = thread & Int32(QUANT_TILE - 1)
    half = thread >> Int32(7)
    gate_words = cute.make_tensor(cute.recast_ptr(gate, dtype=Int32), cute.make_layout((FP8_TILE_BYTES // 4,)))
    up_words = cute.make_tensor(cute.recast_ptr(up, dtype=Int32), cute.make_layout((FP8_TILE_BYTES // 4,)))
    d_hidden_words = cute.make_tensor(cute.recast_ptr(d_hidden, dtype=Uint32),
                                      cute.make_layout((BF16_TILE_BYTES // 4,)))
    d_up_words = cute.make_tensor(cute.recast_ptr(d_up_staging, dtype=Uint32),
                                  cute.make_layout((BF16_TILE_BYTES // 4,)))
    # The row's packed scale word: byte (row % 32) * 16 + (row / 32) * 4 of the 512 B tile.
    scale_word = (row & Int32(31)) * Int32(4) + (row >> Int32(5))
    gate_scale_words = cute.make_tensor(cute.recast_ptr(gate_scales, dtype=Int32), cute.make_layout((128,)))
    up_scale_words = cute.make_tensor(cute.recast_ptr(up_scales, dtype=Int32), cute.make_layout((128,)))
    gate_scale = gate_scale_words[scale_word]
    up_scale = up_scale_words[scale_word]
    block_pair = ((row >> Int32(1)) & Int32(1)) ^ half
    rotation = row >> Int32(2)

    gate_payload = cute.make_rmem_tensor((PAYLOAD_WORDS,), Int32)
    up_payload = cute.make_rmem_tensor((PAYLOAD_WORDS,), Int32)
    d_hidden_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    gate_values = cute.make_rmem_tensor((BLOCK_ELEMENTS,), Float32)
    up_values = cute.make_rmem_tensor((BLOCK_ELEMENTS,), Float32)
    d_gate_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    d_up_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    d_gate_payload = cute.make_rmem_tensor((PAYLOAD_WORDS,), Int32)
    d_up_payload = cute.make_rmem_tensor((PAYLOAD_WORDS,), Int32)
    partial = Float32(0.0)
    d_gate_scale_pair = Int32(0)
    d_up_scale_pair = Int32(0)
    for j in cutlass.range(2, unroll=1):
        parity = (row + j) & Int32(1)
        block = block_pair * Int32(2) + parity
        for k in cutlass.range_constexpr(PAYLOAD_WORDS):
            column = (block << Int32(5)) + (((rotation + Int32(k)) & Int32(7)) << Int32(2))
            gate_payload[k] = gate_words[(row << Int32(5)) + (column >> Int32(2))]
            up_payload[k] = up_words[(row << Int32(5)) + (column >> Int32(2))]
            d_hidden_pairs[2 * k] = d_hidden_words[(row << Int32(6)) + (column >> Int32(1))]
            d_hidden_pairs[2 * k + 1] = d_hidden_words[(row << Int32(6)) + (column >> Int32(1)) + Int32(1)]
        shift = block << Int32(3)
        dequantize_block(gate_payload, (gate_scale >> shift) & Int32(0xFF), gate_values)
        dequantize_block(up_payload, (up_scale >> shift) & Int32(0xFF), up_values)
        for pair in cutlass.range_constexpr(PAIRS_PER_BLOCK):
            bits = d_hidden_pairs[pair]
            d_hidden_low = (bits << Uint32(16)).bitcast(Float32)
            d_hidden_high = (bits & Uint32(0xFFFF0000)).bitcast(Float32)
            d_gate_low, d_up_low, hidden_low = glu_backward(
                gate_values[2 * pair], up_values[2 * pair], d_hidden_low, limit, clamped,
                situ, situ_beta1, situ_beta2)
            d_gate_high, d_up_high, hidden_high = glu_backward(
                gate_values[2 * pair + 1], up_values[2 * pair + 1], d_hidden_high, limit, clamped,
                situ, situ_beta1, situ_beta2)
            d_gate_pairs[pair] = cvt_bf16x2(d_gate_low, d_gate_high)
            d_up_pairs[pair] = cvt_bf16x2(d_up_low, d_up_high)
            partial = router_partial(partial, inverse_weight, d_hidden_low, d_hidden_high,
                                     hidden_low, hidden_high)
        # Block 2p + parity's scale byte goes to byte ``parity`` of the pair.
        d_gate_scale_pair = d_gate_scale_pair | (quantize_pairs(d_gate_pairs, d_gate_payload) << (parity << Int32(3)))
        d_up_scale_pair = d_up_scale_pair | (quantize_pairs(d_up_pairs, d_up_payload) << (parity << Int32(3)))
        for k in cutlass.range_constexpr(PAYLOAD_WORDS):
            column = (block << Int32(5)) + (((rotation + Int32(k)) & Int32(7)) << Int32(2))
            gate_words[(row << Int32(5)) + (column >> Int32(2))] = d_gate_payload[k]
            up_words[(row << Int32(5)) + (column >> Int32(2))] = d_up_payload[k]
            d_hidden_words[(row << Int32(6)) + (column >> Int32(1))] = d_gate_pairs[2 * k]
            d_hidden_words[(row << Int32(6)) + (column >> Int32(1)) + Int32(1)] = d_gate_pairs[2 * k + 1]
            d_up_words[(row << Int32(6)) + (column >> Int32(1))] = d_up_pairs[2 * k]
            d_up_words[(row << Int32(6)) + (column >> Int32(1)) + Int32(1)] = d_up_pairs[2 * k + 1]
    # Two scale bytes per gradient over the input scale tiles: halfword p of the row's word.
    gate_scale_halves = cute.make_tensor(cute.recast_ptr(gate_scales, dtype=Uint16), cute.make_layout((256,)))
    up_scale_halves = cute.make_tensor(cute.recast_ptr(up_scales, dtype=Uint16), cute.make_layout((256,)))
    gate_scale_halves[(scale_word << Int32(1)) + block_pair] = Uint16(d_gate_scale_pair)
    up_scale_halves[(scale_word << Int32(1)) + block_pair] = Uint16(d_up_scale_pair)
    return partial


@cute.jit
def transpose(d_gate_bf16: cute.Pointer, d_up_bf16: cute.Pointer, d_gate_t: cute.Pointer,
              d_gate_sc_t: cute.Pointer, d_up_t: cute.Pointer, d_up_sc_t: cute.Pointer, thread: Int32) -> None:
    """The transposed quantization (``quantize_tile``) of the BF16 d_gate tile by threads 0-127
    and of the BF16 d_up tile by threads 128-255."""
    if thread < Int32(QUANT_TILE):
        quantize_tile(d_gate_bf16, d_gate_t, d_gate_sc_t, d_gate_t, d_gate_sc_t, thread, QUANT_TILE, False, True)
    else:
        quantize_tile(d_up_bf16, d_up_t, d_up_sc_t, d_up_t, d_up_sc_t, thread - Int32(QUANT_TILE), QUANT_TILE,
                      False, True)




# ---- the routed SwiGLU backward fused into the routed Down dgrad epilogue (BF16 Gate / Up context) ----
#
# The Down dgrad's 2-CTA 256 x 256 tile leaves each CTA's epilogue 128 rows (one per thread: TMEM lane = token
# row) x 256 intermediate columns, i.e. two 128 x 128 SwiGLU tiles, processed as eight 32-column subtiles.
# The single 256-column accumulator is handed back to the next tile's MMA early: the eight subtiles are first
# read as FP32, rounded to BF16 (the dH the unfused path stored) and written as packed pairs to TMEM columns the
# block-scaled mainloop does not use (16 per subtile: four subtiles after the A scale slots, four after the B
# scale slots); the subtile loop then reads them back from there, while the MMA of the next tile runs.
DSWIGLU_SUBTILES = 8  # 32-column subtiles of the routed Down dgrad's 256-column tile
DSWIGLU_STAGE_TMEM_COLUMN = 288  # subtile s's 16 packed columns: 288 + 16 s (s < 4), 448 + 16 (s - 4)
DSWIGLU_STAGE_TMEM_GAP = 96
# Per epilogue warp: three 32 x 32 BF16 staging tiles (d_gate, d_up, w * h) for the column quantizations, 64 B
# rows whose four 16 B chunks are XOR-swizzled by (row / 2) % 4 (conflict-free row stores and ldmatrix.trans).
DSWIGLU_WARP_TILE_BYTES = 32 * BLOCK_ELEMENTS * 2
DSWIGLU_STAGING_BYTES = 3 * DSWIGLU_WARP_TILE_BYTES


@dsl_user_op
def _tmem_store_32x32b_x16(address: Int32, words: list, *, loc=None, ip=None) -> None:
    """``tcgen05.st.sync.aligned.32x32b.x16.b32``: the warp's 32 TMEM lanes, 16 columns from ``address``."""
    llvm.inline_asm(
        None, [Int32(address).ir_value(loc=loc, ip=ip)] + [Uint32(w).ir_value(loc=loc, ip=ip) for w in words],
        "tcgen05.st.sync.aligned.32x32b.x16.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, "
        "$14, $15, $16};",
        "r" + ",r" * 16, has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


@dsl_user_op
def _tmem_wait_store(*, loc=None, ip=None) -> None:
    """``tcgen05.wait::st.sync.aligned``: this thread's TMEM stores are complete."""
    llvm.inline_asm(None, [], "tcgen05.wait::st.sync.aligned;", "~{memory}", has_side_effects=True, asm_dialect=0,
                    loc=loc, ip=ip)


@dsl_user_op
def _tmem_load_32x32b_x16(address: Int32, *, loc=None, ip=None) -> list:
    """``tcgen05.ld.sync.aligned.32x32b.x16.b32`` and its ``wait::ld`` in one asm block: 16 columns of the
    thread's lane from ``address``."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 16), [Int32(address).ir_value(loc=loc, ip=ip)],
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 {$0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, "
        "$15}, [$16];\ntcgen05.wait::ld.sync.aligned;",
        "=r," * 16 + "r,~{memory}", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)
    return [Uint32(llvm.extractvalue(T.i32(), result, [k], loc=loc, ip=ip)) for k in range(16)]


@dsl_user_op
def _load_global_v4(address: Int64, *, loc=None, ip=None) -> list:
    """``ld.global.v4.b32`` (16 B); a side effect, so it stays after the caller's readiness wait."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 4), [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];", "=r,=r,=r,=r,l,~{memory}", has_side_effects=True,
        asm_dialect=0, loc=loc, ip=ip)
    return [Uint32(llvm.extractvalue(T.i32(), result, [k], loc=loc, ip=ip)) for k in range(4)]


@dsl_user_op
def _store_global_b32(address: Int64, value: Int32, *, loc=None, ip=None) -> None:
    """``st.global.b32``: one row's scale word (its four block scale bytes)."""
    llvm.inline_asm(None, [Int64(address).ir_value(loc=loc, ip=ip), Int32(value).ir_value(loc=loc, ip=ip)],
                    "st.global.b32 [$0], $1;", "l,r,~{memory}", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


@cute.jit
def _load_context_block(address: Int64, pairs: cute.Tensor) -> None:
    """A row's 32 BF16 context values (64 B at ``address``) as 16 packed pairs."""
    for chunk in cutlass.range_constexpr(4):
        words = _load_global_v4(address + Int64(16 * chunk))
        for k in cutlass.range_constexpr(4):
            pairs[4 * chunk + k] = words[k]


@cute.jit
def _row_block_amax(pairs: cute.Tensor) -> Float32:
    """The amax of one 32-element block held as 16 packed BF16 pairs."""
    amax_pair = pairs[0]
    for k in cutlass.range_constexpr(1, PAIRS_PER_BLOCK):
        amax_pair = _abs_max_xorsign_bf16x2(amax_pair, pairs[k])
    return _amax_float(amax_pair)


@cute.jit
def store_acc_dswiglu(tiled_copy_t2r, tTR_tAcc, tTR_rAcc, acc_pipeline, acc_consumer_state, acc_tmem: Int32,
                      thread: Int32, epilogue_barrier, staging: cute.Pointer, local_row0: Int32, token0: Int32,
                      tile_column: Int32, intermediate_size: Int32, macrobatch_size: Int32, outputs: list,
                      router_weights: cute.Tensor, schedule_peer_rank: cute.Tensor, d_router_partials: cute.Tensor,
                      waits: list, limit: Float32, clamped: cutlass.Constexpr[bool],
                      situ: cutlass.Constexpr[bool] = False, situ_beta1=None, situ_beta2=None):
    """The routed Down dgrad epilogue with the SwiGLU backward fused in (BF16 Gate / Up context), the BF16
    backward's and Mega MoE's structure: dH never leaves the kernel.  Thread ``t`` (0-127) owns tile row ``t``
    (token ``local_row0 + t`` of the macrobatch, ``token0 + t`` of the schedule) and its 256 columns
    (``tile_column`` the 256-column tile; a tail tile has four subtiles).

    The router weight w enters here, as in the routed SwiGLU backward task it replaces (``compute``): per
    element, d_gate / d_up = SwiGLU backward of ``w * dH`` (dH rounded to BF16), the router partial accumulates
    ``dH * h`` (unscaled dH) per 128-column block, and ``w * h`` is Wgrad-down's operand.  Per 32-column subtile:
    the thread's Gate / Up context (64 B each, loaded one subtile ahead into registers: no shared memory and no
    exposed latency); dH from TMEM (see the module notes); d_gate and d_up quantized along the row (the thread's
    one 32-element block: 32 e4m3 bytes by one 32 B store, the scale byte gathered into the row's scale word of
    the 128-column scale tile, stored after the block's fourth subtile); d_gate, d_up and w * h written to the
    warp's three 32 x 32 staging tiles and quantized along the column (``ldmatrix.trans``: lane l takes column
    ``8 (l % 4) + l / 4``, its 32 rows one block, 32 e4m3 bytes and the scale byte to the transposed tensors).

    ``outputs``: d_gate, d_up (e4m3 (M, I)), d_gate_sc, d_up_sc (their scale tiles), d_gate_t, d_up_t, hidden_t
    (e4m3 (I, M)), d_gate_sc_t, d_up_sc_t, hidden_sc_t, gate, up (the BF16 context (M, I)).  ``waits``:
    (replayed_gate_up_ready, its index, 1 when the context is a replay's (read only once this tile's replayed Gate
    and Up epilogues stored it), reverse_dispatch_done, generation, minibatches per macrobatch, required
    arrivals: the router partials of the slot's minibatch g are written once the pushes of g - mpm have read
    them).  ``staging``: the D stages (``DSWIGLU_STAGING_BYTES`` per warp).  Ends with every thread's global
    stores fenced against the async proxy (the GEMMs' TMA loads read them) and an epilogue barrier: the caller's
    readiness arrival follows, and the next epilogue may write the staging tiles.
    """
    (d_gate, d_up, d_gate_sc, d_up_sc, d_gate_t, d_up_t, hidden_t, d_gate_sc_t, d_up_sc_t, hidden_sc_t, gate,
     up) = outputs
    (replayed_gate_up_ready, context_index, context_is_replay, reverse_dispatch_done, generation,
     minibatches_per_macrobatch, reverse_dispatch_required) = waits
    lane = thread & Int32(31)
    warp = thread >> Int32(5)
    local_token = local_row0 + thread
    first_column = tile_column * Int32(DSWIGLU_SUBTILES * BLOCK_ELEMENTS)
    subtiles = cutlass.min(Int32(DSWIGLU_SUBTILES), (intermediate_size - first_column) // Int32(BLOCK_ELEMENTS))
    tiles_i = intermediate_size // Int32(QUANT_TILE)
    tiles_m = macrobatch_size // Int32(QUANT_TILE)
    row_tile = local_row0 // Int32(QUANT_TILE)
    lane_tmem = acc_tmem + ((warp * Int32(32)) << Int32(16))  # this warp's 32 TMEM lanes
    if context_is_replay != Int32(0):
        if thread == Int32(0):
            _counter_wait_gpu(replayed_gate_up_ready, context_index, Int32(4))
        named_barrier_sync_unaligned(epilogue_barrier)
    row_offset = (Int64(local_token) * Int64(intermediate_size) + Int64(first_column))
    gate_row = gate.iterator.toint() + row_offset * Int64(2)
    up_row = up.iterator.toint() + row_offset * Int64(2)
    gate_next = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    up_next = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    # Subtile 0's context while the MMA still runs.
    _load_context_block(gate_row, gate_next)
    _load_context_block(up_row, up_next)

    acc_pipeline.consumer_wait(acc_consumer_state)
    for subtile in cutlass.range_constexpr(DSWIGLU_SUBTILES):
        cute.copy(tiled_copy_t2r, tTR_tAcc[(None, None, None, subtile)], tTR_rAcc)
        cute.arch.fence_view_async_tmem_load()
        _tmem_store_32x32b_x16(
            lane_tmem + Int32(DSWIGLU_STAGE_TMEM_COLUMN + 16 * subtile + DSWIGLU_STAGE_TMEM_GAP * (subtile // 4)),
            [cvt_bf16x2(tTR_rAcc[2 * pair], tTR_rAcc[2 * pair + 1]) for pair in range(PAIRS_PER_BLOCK)])
    _tmem_wait_store()
    with cute.arch.elect_one():
        acc_pipeline.consumer_release(acc_consumer_state)
    weight = Float32(router_weights[token0 + thread])
    peer = schedule_peer_rank[token0 + thread]

    gate_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    up_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    dh = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    d_gate_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    d_up_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    hidden_pairs = cute.make_rmem_tensor((PAIRS_PER_BLOCK,), Uint32)
    partial = Float32(0.0)
    partial_first = Float32(0.0)
    gate_scale_word = Int32(0)
    up_scale_word = Int32(0)
    stage = staging.toint() + warp * Int32(DSWIGLU_STAGING_BYTES)
    # The staging row this lane writes (its own) and the ldmatrix row / chunk it addresses.
    write_row = stage + lane * Int32(2 * BLOCK_ELEMENTS)
    write_swizzle = (lane >> Int32(1)) & Int32(3)
    read_row = Int32(2) * (lane >> Int32(3)) + (lane & Int32(1))
    read_chunk = ((lane & Int32(7)) >> Int32(1)) ^ (lane >> Int32(3))  # swizzled: ((row / 2) % 4) = lane / 8
    column_lane = Int32(8) * (lane & Int32(3)) + (lane >> Int32(2))
    for subtile in cutlass.range(subtiles, unroll=1):
        for k in cutlass.range_constexpr(PAIRS_PER_BLOCK):
            gate_pairs[k] = gate_next[k]
            up_pairs[k] = up_next[k]
        if subtile + Int32(1) < subtiles:
            _load_context_block(gate_row + Int64((subtile + Int32(1)) * Int32(2 * BLOCK_ELEMENTS)), gate_next)
            _load_context_block(up_row + Int64((subtile + Int32(1)) * Int32(2 * BLOCK_ELEMENTS)), up_next)
        words = _tmem_load_32x32b_x16(lane_tmem + Int32(DSWIGLU_STAGE_TMEM_COLUMN) + subtile * Int32(16)
                                      + (subtile >> Int32(2)) * Int32(DSWIGLU_STAGE_TMEM_GAP))
        for k in cutlass.range_constexpr(PAIRS_PER_BLOCK):
            dh[k] = words[k]
        for pair in cutlass.range_constexpr(PAIRS_PER_BLOCK):
            bits = dh[pair]
            d_hidden_low = (bits << Uint32(16)).bitcast(Float32)
            d_hidden_high = (bits & Uint32(0xFFFF0000)).bitcast(Float32)
            gate_low = (gate_pairs[pair] << Uint32(16)).bitcast(Float32)
            gate_high = (gate_pairs[pair] & Uint32(0xFFFF0000)).bitcast(Float32)
            up_low = (up_pairs[pair] << Uint32(16)).bitcast(Float32)
            up_high = (up_pairs[pair] & Uint32(0xFFFF0000)).bitcast(Float32)
            d_gate_low, d_up_low, hidden_low = glu_backward(
                gate_low, up_low, d_hidden_low * weight, limit, clamped, situ, situ_beta1, situ_beta2)
            d_gate_high, d_up_high, hidden_high = glu_backward(
                gate_high, up_high, d_hidden_high * weight, limit, clamped, situ, situ_beta1, situ_beta2)
            d_gate_pairs[pair] = cvt_bf16x2(d_gate_low, d_gate_high)
            d_up_pairs[pair] = cvt_bf16x2(d_up_low, d_up_high)
            hidden_pairs[pair] = cvt_bf16x2(hidden_low * weight, hidden_high * weight)
            partial = router_partial_unscaled(partial, d_hidden_low, d_hidden_high, hidden_low, hidden_high)
        column0 = first_column + subtile * Int32(BLOCK_ELEMENTS)
        # Row blocks: d_gate and d_up, one 32-element block each (the thread's row).
        shift = (subtile & Int32(3)) << Int32(3)
        gate_byte, gate_words = _encode_words([d_gate_pairs[k] for k in range(PAIRS_PER_BLOCK)],
                                              _row_block_amax(d_gate_pairs))
        up_byte, up_words = _encode_words([d_up_pairs[k] for k in range(PAIRS_PER_BLOCK)], _row_block_amax(d_up_pairs))
        row_address = Int64(local_token) * Int64(intermediate_size) + Int64(column0)
        _store_global_v8(d_gate.iterator.toint() + row_address, gate_words)
        _store_global_v8(d_up.iterator.toint() + row_address, up_words)
        gate_scale_word = gate_scale_word | (gate_byte << shift)
        up_scale_word = up_scale_word | (up_byte << shift)
        if (subtile & Int32(3)) == Int32(3):
            # The row's scale word of this 128-column block: byte (row % 32) * 16 + (row / 32) * 4 of its tile.
            scale_address = ((Int64(row_tile) * Int64(tiles_i) + Int64(column0 >> Int32(7))) * Int64(SF_TILE_BYTES)
                             + Int64(lane * Int32(16) + warp * Int32(4)))
            _store_global_b32(d_gate_sc.iterator.toint() + scale_address, gate_scale_word)
            _store_global_b32(d_up_sc.iterator.toint() + scale_address, up_scale_word)
            gate_scale_word = Int32(0)
            up_scale_word = Int32(0)
            if subtile == Int32(3):
                partial_first = partial
                partial = Float32(0.0)
        # Column blocks: d_gate, d_up and w * h through the warp's staging tiles.
        for job in cutlass.range_constexpr(3):
            source = (d_gate_pairs, d_up_pairs, hidden_pairs)[job]
            for chunk in cutlass.range_constexpr(4):
                _store_shared_v4_words(write_row + Int32(job * DSWIGLU_WARP_TILE_BYTES)
                                       + ((Int32(chunk) ^ write_swizzle) << Int32(4)),
                                       [source[4 * chunk + k] for k in range(4)])
        cute.arch.sync_warp()
        feature = column0 + column_lane
        for job in cutlass.range_constexpr(3):
            registers = []
            for x in cutlass.range_constexpr(4):
                registers.extend(_ldmatrix_x4_trans(
                    stage + Int32(job * DSWIGLU_WARP_TILE_BYTES) + (Int32(8 * x) + read_row) * Int32(2 * BLOCK_ELEMENTS)
                    + (read_chunk << Int32(4))))
            amax_pair = registers[0]
            for k in cutlass.range_constexpr(1, len(registers)):
                amax_pair = _abs_max_xorsign_bf16x2(amax_pair, registers[k])
            byte, words = _encode_words(registers, _amax_float(amax_pair))
            _store_global_v8((d_gate_t, d_up_t, hidden_t)[job].iterator.toint()
                             + Int64(feature) * Int64(macrobatch_size) + Int64(local_row0 + warp * Int32(32)), words)
            _store_global_u8((d_gate_sc_t, d_up_sc_t, hidden_sc_t)[job].iterator.toint()
                             + (Int64(feature >> Int32(7)) * Int64(tiles_m) + Int64(row_tile)) * Int64(SF_TILE_BYTES)
                             + Int64((feature & Int32(31)) * Int32(16) + ((feature & Int32(127)) >> Int32(5)) * Int32(4)
                                     + warp), byte)
        cute.arch.sync_warp()  # the staging tiles are rewritten by the next subtile
    acc_consumer_state.advance()
    # The router partials of the slot's minibatch g are read by the pushes of g - mpm's: those first.
    if generation >= minibatches_per_macrobatch:
        if thread == Int32(0):
            _counter_wait_gpu(reverse_dispatch_done, generation - minibatches_per_macrobatch,
                              reverse_dispatch_required)
        named_barrier_sync_unaligned(epilogue_barrier)
    if peer >= Int32(0):
        block = tile_column * Int32(2)
        if subtiles > Int32(4):
            d_router_partials[local_token, block] = partial_first
            d_router_partials[local_token, block + Int32(1)] = partial
        else:
            d_router_partials[local_token, block] = partial_first
    # Every thread's global stores before the caller's readiness arrival (async-proxy readers: the TMA loads).
    _fence_proxy_async_global()
    named_barrier_sync_unaligned(epilogue_barrier)
    return acc_consumer_state


__all__ = ["compute_e4m3_context", "store_acc_dswiglu", "transpose"]
