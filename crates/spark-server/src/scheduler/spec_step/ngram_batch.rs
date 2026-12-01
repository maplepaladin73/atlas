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
    if model.eager_prompt_lookup() {
        crate::scheduler::hy4_width::record_verify_cost(total_rows, verify_us as f64 / 1000.0);
    }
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
    let lanes = active.len();
    // Batched multi-lane propose: one joint drafter pass for every lane
    // that may speculate, so the correction head and dense trunk amortize
    // across the batch instead of serializing one drafter pass per lane.
    // Falls back to per-lane propose when the model cannot batch, when
    // fewer than two lanes participate, or when the joint width does not
    // fit every participant's remaining context.
    let widths: Vec<usize> = active
        .iter()
        .map(|a| {
            if a.finished {
                0
            } else {
                planned_width(model, a, proposer.max_chain(), lanes)
            }
        })
        .collect();
    let mut participants: Vec<usize> = (0..active.len()).filter(|&i| widths[i] > 0).collect();
    let mut batched: Vec<(usize, Vec<u32>)> = Vec::new();
    if participants.len() >= 2 {
        let uniform = participants.iter().map(|&i| widths[i]).max().unwrap_or(0);
        participants.retain(|&i| {
            draft_count(
                crate::scheduler::hy4_width::width_cap(),
                model.verify_context_limit(),
                active[i].seq.seq_len,
            ) >= uniform
        });
        if participants.len() >= 2 && uniform > 0 {
            let mut order = Vec::with_capacity(participants.len());
            let mut bonuses = Vec::with_capacity(participants.len());
            let mut seq_refs = Vec::new();
            let wanted: Vec<bool> = (0..active.len())
                .map(|i| participants.contains(&i))
                .collect();
            for (i, a) in active.iter_mut().enumerate() {
                if wanted[i] {
                    order.push(i);
                    bonuses.push(a.last_token);
                    seq_refs.push(&mut a.seq);
                }
            }
            match model.eager_draft_multi(&bonuses, uniform, &mut seq_refs, 0) {
                Ok(Some(chains)) => {
                    if chains.len() == order.len()
                        && chains.iter().all(|chain| chain.len() == uniform)
                    {
                        for (pos, chain) in chains.into_iter().enumerate() {
                            let mut chain = chain;
                            chain.truncate(widths[order[pos]]);
                            batched.push((order[pos], chain));
                        }
                        tracing::info!(
                            "HY4_LOOKUP_PROPOSE_BATCH lanes={} uniform={uniform} widths={:?}",
                            order.len(),
                            participants.iter().map(|&i| widths[i]).collect::<Vec<_>>(),
                        );
                    }
                }
                Ok(None) => {}
                Err(error) => {
                    for &i in &order {
                        active[i].engine_error = Some(format!("{error:#}"));
                        active[i].finished = true;
                    }
                }
            }
        }
    }
    let got: Vec<bool> = {
        let mut flags = vec![false; active.len()];
        for &(i, _) in &batched {
            flags[i] = true;
        }
        flags
    };
    let mut batched = batched.into_iter();
    for (i, a) in active.iter_mut().enumerate() {
        if a.finished {
            continue;
        }
        if got[i] {
            let (_, chain) = batched.next().unwrap();
            if !chain.is_empty() {
                a.pending_drafts = chain;
            }
            a.last_token_time = Instant::now();
            continue;
        }
        match propose(model, a, proposer, lanes) {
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
