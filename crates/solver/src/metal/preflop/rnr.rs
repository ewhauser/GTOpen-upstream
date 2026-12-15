//! "Trust the read" (preflop/rnr.rs) on Metal, normal plan only, as
//! `preflop/gpu/rnr.rs`: `pf_rnr_mix` (rnr.metal) writes each ruled seat's
//! behavioral mixture of its read and its free type into the forced-policy
//! table each pass, and a pass is a "role" (seat modes, forced offsets and
//! arena offsets) swapped into the engine around the shared sweep code. The
//! host tables are the CUDA engine's (`rnr_plan.rs`).
use super::rnr_plan::Plan;
use super::*;
use crate::preflop::rnr::PfTrustReadout;

struct Role {
    src: DBuf,
    foff: Option<DBuf>,
    free_off: bool,
}

pub(super) struct GpuRnr {
    _pipelines: Arc<dev::Pipelines>,
    k_mix: Kernel,
    pub(super) trust: f32,
    pub(super) hero: usize,
    pub(super) seats: Vec<usize>,
    free_len: usize,
    /// Arena offsets with the ruled seats' nodes at their free blocks.
    d_off_free: DBuf,
    /// Forced offsets with the ruled seats' unlocked nodes at their mixture.
    d_foff_mixed: DBuf,
    /// [mixed, learn 0..k, read 0..k]
    roles: Vec<Role>,
    d_src_zero: DBuf,
    // ruled-seat action nodes, by tree level, and per-node mix inputs
    d_nodes: DBuf,
    spans: Vec<(u32, u32)>,
    d_loc: DBuf,
    d_lock: DBuf,
    d_mix_off: DBuf,
    d_rs: DBuf,
    d_rf_in: DBuf,
    d_rf_out: DBuf,
    d_rf: DBuf,
}

impl GpuRnr {
    pub(super) fn new(device: &Device, p: Plan) -> Result<Self, String> {
        let pipelines = dev::pipelines(device, include_str!("rnr.metal"), &["pf_rnr_mix"])?;
        let up_u = |v: &[u32]| up_or(device, v, 0u32);
        let up_i = |v: &[i32]| dbuf(device, v);
        let k = p.seats.len();
        let mut roles = vec![Role {
            src: up_i(&p.src_mixed),
            foff: None,
            free_off: true,
        }];
        for j in 0..k {
            roles.push(Role {
                src: up_i(&p.src_learn[j]),
                foff: None,
                free_off: true,
            });
        }
        for j in 0..k {
            roles.push(Role {
                src: up_i(&p.src_read[j]),
                foff: Some(up_u(&p.foff_read[j])),
                free_off: false,
            });
        }
        let mut rf = vec![0f32; p.rf_blocks.max(1) * NUM_CLASSES];
        for j in 0..k {
            for h in 0..NUM_CLASSES {
                rf[j * NUM_CLASSES + h] = class_prob(h);
            }
        }
        Ok(Self {
            k_mix: Kernel::new(&pipelines, "pf_rnr_mix", BLOCK)?,
            _pipelines: pipelines,
            trust: p.trust,
            hero: p.hero,
            seats: p.seats,
            free_len: p.free_len,
            d_off_free: up_u(&p.off_free),
            d_foff_mixed: up_u(&p.foff_mixed),
            roles,
            d_src_zero: dzero(device, p.src_mixed.len().max(1) * 4),
            d_nodes: up_u(&p.nodes),
            spans: p.spans,
            d_loc: up_u(&p.loc),
            d_lock: up_u(&p.lock),
            d_mix_off: up_u(&p.mix_off),
            d_rs: up_or(device, &p.rs, 0f32),
            d_rf_in: up_u(&p.rf_in),
            d_rf_out: up_u(&p.rf_out),
            d_rf: dbuf(device, &rf),
        })
    }

    fn n_nodes(&self) -> u32 {
        self.spans.iter().map(|s| s.1).sum()
    }
}

impl PreflopGpu {
    /// Recompute every ruled seat's mixture: mode 0 from the free types'
    /// current strategies (learning), else from their averages, at trust t.
    fn rnr_mix(&self, rec: &mut Rec, r: &GpuRnr, mode: i32, t: f32) -> Result<(), String> {
        let base = self.arena_len as u32;
        for &(start, count) in &r.spans {
            let (grid, width) = cfg(count);
            go(rec, &r.k_mix, grid, width, |a| {
                a.b(&r.d_nodes)
                    .v(start as i32)
                    .v(count as i32)
                    .b(&self.d_na)
                    .b(&r.d_loc)
                    .v(base)
                    .b(&self.d_regrets)
                    .b(&self.d_strat)
                    .v(mode)
                    .b(&r.d_lock)
                    .b(&r.d_mix_off)
                    .b(&self.d_forced)
                    .b(&r.d_rs)
                    .b(&r.d_rf_in)
                    .b(&r.d_rf_out)
                    .b(&r.d_rf)
                    .v(t);
            })?;
        }
        Ok(())
    }

    /// Run `f` with role `i`'s tables swapped into the engine.
    fn rnr_with_role<T>(
        &mut self,
        r: &mut GpuRnr,
        i: usize,
        f: impl FnOnce(&mut Self, &mut GpuRnr) -> Result<T, String>,
    ) -> Result<T, String> {
        let swap = |g: &mut Self, r: &mut GpuRnr| {
            let role = &mut r.roles[i];
            std::mem::swap(&mut g.d_src, &mut role.src);
            match role.foff.as_mut() {
                Some(fo) => std::mem::swap(&mut g.d_foff, fo),
                None => std::mem::swap(&mut g.d_foff, &mut r.d_foff_mixed),
            }
            if role.free_off {
                std::mem::swap(&mut g.d_off, &mut r.d_off_free);
            }
        };
        swap(self, r);
        let out = f(self, r);
        swap(self, r);
        out
    }

    /// One iteration of the trust game: the hero's pass, each free type's,
    /// then DCFR discounting of the main and free arenas.
    pub(super) fn try_iterate_rnr(
        &mut self,
        iteration: &mut u32,
        stop: Option<&AtomicBool>,
    ) -> Result<bool, String> {
        let stopped = || stop.is_some_and(|f| f.load(Ordering::Relaxed));
        let mut r = self.rnr.take().expect("trust dial engine");
        let result = self.rnr_iterate_with(&mut r, iteration, &stopped);
        self.rnr = Some(r);
        result
    }

    fn rnr_iterate_with(
        &mut self,
        r: &mut GpuRnr,
        iteration: &mut u32,
        stopped: &dyn Fn() -> bool,
    ) -> Result<bool, String> {
        let k = r.seats.len();
        let mut passes = vec![(r.hero as i32, 0usize)];
        passes.extend(r.seats.iter().enumerate().map(|(j, &q)| (q as i32, 1 + j)));
        let trust = r.trust;
        // Buffers are bound when a dispatch is encoded, so swapping the
        // role tables between passes of one command buffer is safe.
        let mut rec = self.rec();
        for (p, role) in passes {
            if stopped() {
                rec.finish()?;
                return Ok(false);
            }
            self.rnr_mix(&mut rec, r, 0, trust)?;
            self.rnr_with_role(r, role, |g, _| g.sweep(&mut rec, p, 0))?;
        }
        debug_assert_eq!(r.roles.len(), 1 + 2 * k);
        if stopped() {
            rec.finish()?;
            return Ok(false);
        }
        *iteration += 1;
        let (pos, neg, sd) = Self::factors(*iteration);
        // main arenas, as try_iterate_counter (frozen sums kept)
        self.discount(
            &mut rec,
            &self.d_act_nodes,
            self.n_act as i32,
            &self.d_off,
            &self.d_src,
            pos,
            neg,
            sd,
        )?;
        // free arenas: regrets and sums
        let n_free = r.n_nodes() as i32;
        if n_free > 0 {
            self.discount(
                &mut rec,
                &r.d_nodes,
                n_free,
                &r.d_off_free,
                &r.d_src_zero,
                pos,
                neg,
                sd,
            )?;
        }
        rec.finish()?;
        Ok(true)
    }

    /// Average-strategy evaluation of seats `ps` under role `role` (mixture
    /// at `t` from the free averages already in the forced table): per seat
    /// (best response, average) at the root. Each root read waits for the
    /// GPU, as CUDA's download does.
    fn rnr_eval_role(
        &mut self,
        r: &mut GpuRnr,
        role: usize,
        ps: &[(i32, i32)],
    ) -> Result<Vec<(f64, f64)>, String> {
        self.rnr_with_role(r, role, |g, _| {
            let mut rec = g.rec();
            g.down(&mut rec, 1, -1)?;
            let mut out = Vec::with_capacity(ps.len());
            for &(p, br_mode) in ps {
                g.terminals_masked(&mut rec, p, 0)?;
                let br = if br_mode > 0 {
                    g.up(&mut rec, p, br_mode)?;
                    std::mem::replace(&mut rec, g.rec()).finish()?;
                    g.root_dot()
                } else {
                    0.0
                };
                g.up(&mut rec, p, 1)?;
                std::mem::replace(&mut rec, g.rec()).finish()?;
                out.push((br, g.root_dot()));
            }
            rec.finish()?;
            Ok(out)
        })
    }

    /// Queue the mixture at `t` and wait for it.
    fn rnr_mix_now(&self, r: &GpuRnr, mode: i32, t: f32) -> Result<(), String> {
        let mut rec = self.rec();
        self.rnr_mix(&mut rec, r, mode, t)?;
        rec.finish()
    }

    /// Gaps and EVs of the trust game, as `PreflopSolver::rnr_gaps_and_evs`.
    pub(super) fn rnr_gaps_and_evs(&mut self) -> Result<(Vec<f64>, Vec<f64>), String> {
        let mut r = self.rnr.take().expect("trust dial engine");
        let result = (|| {
            let np = self.np as usize;
            let k = r.seats.len();
            let t = r.trust;
            self.rnr_mix_now(&r, 1, t)?;
            let mut slot_of = vec![None; np];
            for (j, &q) in r.seats.iter().enumerate() {
                slot_of[q] = Some(j);
            }
            let constrained = self.constrained_br.clone();
            let br_mode = |p: usize| if constrained[p] { 3 } else { 2 };
            let others: Vec<(i32, i32)> = (0..np)
                .filter(|&p| slot_of[p].is_none())
                .map(|p| (p as i32, br_mode(p)))
                .collect();
            let mut gaps = vec![0f64; np];
            let mut evs = vec![0f64; np];
            for (&(p, _), (br, avg)) in others.iter().zip(self.rnr_eval_role(&mut r, 0, &others)?) {
                gaps[p as usize] = br - avg;
                evs[p as usize] = avg;
            }
            for j in 0..k {
                let q = r.seats[j];
                let read = self.rnr_eval_role(&mut r, 1 + k + j, &[(q as i32, br_mode(q))])?[0];
                let free = self.rnr_eval_role(&mut r, 1 + j, &[(q as i32, 3)])?[0];
                gaps[q] = free.0 - free.1;
                evs[q] = t as f64 * read.1 + (1.0 - t as f64) * free.1;
            }
            Ok((gaps, evs))
        })();
        self.rnr = Some(r);
        result
    }

    /// The trust readout from the device arenas.
    pub(super) fn rnr_readout(&mut self) -> Result<PfTrustReadout, String> {
        let mut r = self.rnr.take().expect("trust dial engine");
        let result = (|| {
            let hero = r.hero as i32;
            let mut ev = [0f64; 3];
            for (i, m) in [1.0f32, r.trust, 0.0].into_iter().enumerate() {
                self.rnr_mix_now(&r, 1, m)?;
                ev[i] = self.rnr_eval_role(&mut r, 0, &[(hero, 0)])?[0].1;
            }
            Ok(PfTrustReadout {
                trust: r.trust as f64,
                hero: r.hero,
                seats: r.seats.clone(),
                hero_ev_vs_read: ev[0],
                hero_ev_vs_mixture: ev[1],
                hero_ev_vs_adapting: ev[2],
            })
        })();
        self.rnr = Some(r);
        result
    }

    /// Copy the free arenas into the CPU solver's `PfFree`.
    pub(super) fn rnr_sync_to_cpu(&self, s: &mut PreflopSolver) -> Result<(), String> {
        let Some(r) = self.rnr.as_ref() else {
            return Ok(());
        };
        if r.free_len == 0 {
            return Ok(());
        }
        let span = self.arena_len..self.arena_len + r.free_len;
        // SAFETY: shared buffers at rest (every call waits for its work).
        let (regs, strat) = unsafe {
            (
                dev::view::<f32>(&self.d_regrets, span.end)[span.clone()].to_vec(),
                dev::view::<f32>(&self.d_strat, span.end)[span].to_vec(),
            )
        };
        s.sync_pf_free();
        match s.pf_free.as_deref() {
            Some(f) if f.hero == r.hero && f.seats == r.seats && f.len == r.free_len => {
                // SAFETY: &mut PreflopSolver, no traversal running
                unsafe {
                    f.regrets.slice_mut().copy_from_slice(&regs);
                    f.strat.slice_mut().copy_from_slice(&strat);
                }
                Ok(())
            }
            _ => Err("the trust dial changed under the GPU solve".into()),
        }
    }
}
