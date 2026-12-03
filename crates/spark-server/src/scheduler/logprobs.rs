// SPDX-License-Identifier: AGPL-3.0-only

//! Logprobs extraction helpers.

use super::*;

/// Extract top-K logprobs from an FP32 logits slice for one token position.
///
/// Computes log-softmax over the logits, extracts the logprob of the sampled
/// token, and returns the top-K alternatives sorted descending by logprob.
pub fn extract_logprobs_from_f32(
    f32_logits: &[f32],
    sampled_token: u32,
    k: usize,
) -> crate::api::TokenLogprobs {
    // SSOT: the log-softmax + top-k math lives in spark-model
    // (`traits::logprobs`), shared with prompt-logprob collection.
    let (logprob, top) = spark_model::traits::logprob_of(f32_logits, sampled_token, k);
    crate::api::TokenLogprobs {
        token_id: sampled_token,
        logprob,
        top,
    }
}

/// Extract logprobs for K positions from the BF16 logits buffer on GPU.
///
/// Copies `[K, vocab_size]` BF16 logits D2H, converts to FP32, and extracts
/// top-K logprobs per position. Returns empty Vec on copy failure.
///
/// `row_base` (batched-MTP E12): first logits row of this sequence's verify
/// span within the shared `[R, vocab]` buffer. Single-sequence callers pass
/// 0 (unchanged behaviour); the batched K=4 verify passes `i*4` for seq i.
pub fn extract_verify_logprobs(
    model: &dyn Model,
    tokens: &[u32],
    k_logprobs: u8,
    row_base: usize,
) -> Vec<crate::api::TokenLogprobs> {
    let k = tokens.len();
    let vocab = model.vocab_size();
    let is_fp32 = model.decode_logits_fp32();
    let elem = if is_fp32 { 4 } else { 2 };
    let mut buf = vec![0u8; k * vocab * elem];
    if model
        .copy_logits_to_host(
            model.logits_buffer_ptr().offset(row_base * vocab * elem),
            &mut buf,
        )
        .is_err()
    {
        return Vec::new();
    }
    let mut f32_logits = Vec::with_capacity(vocab);
    tokens
        .iter()
        .enumerate()
        .map(|(i, &tok)| {
            let slice = &buf[i * vocab * elem..(i + 1) * vocab * elem];
            crate::scheduler::verify_pipeline_helper::dequant_into(
                slice,
                is_fp32,
                vocab,
                &mut f32_logits,
            );
            extract_logprobs_from_f32(&f32_logits, tok, k_logprobs as usize)
        })
        .collect()
}
