// SPDX-License-Identifier: AGPL-3.0-only

use super::*;

#[allow(clippy::too_many_arguments)]
pub(super) fn step_ngram_verify_batch(
    model: &dyn Model,
    active: &mut [ActiveSeq],
    ks: &[usize],
    sched: &crate::scheduler::sched_ctx::SchedCtx,
    proposer: &mut NgramProposer,
    verify_ctx: &crate::scheduler::logit_processors::LogitsContext,
) {
    let t_sync = Instant::now();
    if let Err(e) = model.sync_secondary() {
        tracing::error!("ngram batch sync_secondary: {e:#}");
        for a in active.iter_mut() {
            a.engine_error = Some(format!("{e:#}"));
            a.finished = true;
        }
        return;
    }
    let sync_us = t_sync.elapsed().as_micros();
    let total_rows: usize = ks.iter().sum();
    let mut tokens = Vec::with_capacity(total_rows);
    let mut drafts_per_seq = Vec::with_capacity(active.len());
    for (a, &k) in active.iter_mut().zip(ks.iter()) {
        let mut drafts = std::mem::take(&mut a.pending_drafts);
        a.pending_draft_conf.clear();
        drafts.truncate(k - 1);
        tokens.push(a.last_token);
        tokens.extend_from_slice(&drafts);
        drafts_per_seq.push(drafts);
    }
    let t_verify = Instant::now();
    let verified_all = {
        let mut seq_refs: Vec<_> = active.iter_mut().map(|a| &mut a.seq).collect();
        match model.decode_verify_batched(&tokens, ks, &mut seq_refs, 0) {
            Ok(v) => v,
            Err(e) => {
                tracing::error!("ngram decode_verify_batched (ks={ks:?}): {e:#}");
                for a in active.iter_mut() {
                    a.engine_error = Some(format!("{e:#}"));
                    a.finished = true;
                }
                return;
            }
        }
    };
    let verify_us = t_verify.elapsed().as_micros();
    let mut row_base = 0usize;
    for ((a, drafts), &k) in active.iter_mut().zip(drafts_per_seq.iter()).zip(ks.iter()) {
        a.last_token_time = Instant::now();
        finish_ngram_verify_row(
            model,
            a,
            sched,
            drafts,
            &verified_all[row_base..row_base + k],
            row_base,
            sync_us,
            verify_us,
            proposer,
            verify_ctx,
            false,
        );
        row_base += k;
    }
    for a in active.iter_mut() {
        if a.finished {
            continue;
        }
        match propose(model, a, proposer) {
            Ok(chain) => {
                if !chain.is_empty() {
                    a.pending_drafts = chain;
                }
                a.last_token_time = Instant::now();
            }
            Err(error) => {
                a.engine_error = Some(format!("{error:#}"));
                a.finished = true;
            }
        }
    }
}
