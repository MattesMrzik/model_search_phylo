use std::fmt::Display;
use std::fs::File;
use std::io::Write;

use anyhow::{Context, Result};
use clap::Parser;
use log::info;
use serde::Serialize;

use phyne::likelihood::{ModelSearchCost, TreeSearchCost};
use phyne::optimisers::{BranchOptimiser, ModelOptimiser};
use phyne::phylo_info::PhyloInfoBuilder;
use phyne::pip_model::{PIPCostBuilder, PIPModel};
use phyne::random::DefaultGenerator;
use phyne::substitution_models::{
    dna_models::*, protein_models::*, SubstModel, SubstitutionCostBuilder,
};
use phyne::tkf_model::transducer::{AlifritzMachine, InsertOnlyMachine, SeqLenPrior, ZeroPrior};
use phyne::tkf_model::{TKF91IndelModel, TKF92IndelModel, TKFCostBuilder, TKFIndelCostBuilder};
use phyne::transducer::h20::H20ZeroPrior;
use phyne::transducer::{
    ComposedTransducer, H20Machine, TransducerCostBuilder, TransducerIndelCostBuilder,
};

mod cli;
use crate::cli::{Cli, Config, GapHandling as Gap, SubstModelId};

/// TKF92 per-edge transducer: insertion-only pair machine, sequence-length root
/// prior, and no edge parent prior.
type Tkf92Transducer = ComposedTransducer<InsertOnlyMachine, SeqLenPrior, ZeroPrior>;

fn tkf92_transducer() -> Tkf92Transducer {
    ComposedTransducer::compose(InsertOnlyMachine, SeqLenPrior, ZeroPrior, &[])
}

/// Alifritz transducer: Alifritz edge machine with the sequence-length prior as
/// both the root prior and the edge parent prior.
type AlifritzTransducer = ComposedTransducer<AlifritzMachine, SeqLenPrior, SeqLenPrior>;

fn alifritz_transducer() -> AlifritzTransducer {
    ComposedTransducer::compose(AlifritzMachine, SeqLenPrior, SeqLenPrior, &[])
}

/// TKF92 per-edge transducer without a root prior: insertion-only pair machine
/// with zero root prior and zero edge parent prior.
type NoRootPriorTkfTransducer = ComposedTransducer<InsertOnlyMachine, ZeroPrior, ZeroPrior>;

fn no_root_prior_tkf_transducer() -> NoRootPriorTkfTransducer {
    ComposedTransducer::compose(InsertOnlyMachine, ZeroPrior, ZeroPrior, &[])
}

/// H20 (Holmes 2020) general geometric indel model: three-state pair machine
/// with zero root prior and zero edge parent prior.
type H20Model = ComposedTransducer<H20Machine, H20ZeroPrior, H20ZeroPrior>;

fn h20_model() -> H20Model {
    ComposedTransducer::compose(H20Machine::default(), H20ZeroPrior, H20ZeroPrior, &[])
}

fn optimise_model<C>(cost: C, cfg: &Config) -> Result<C>
where
    C: ModelSearchCost + Display + Clone,
{
    Ok(
        ModelOptimiser::with_stop_condition(cost, cfg.freq_opt, cfg.stop_condition)
            .run()?
            .cost,
    )
}

fn optimise_model_and_branch_lengths<C>(mut cost: C, cfg: &Config) -> Result<C>
where
    C: ModelSearchCost + TreeSearchCost + Display + Clone,
{
    let mut curr_cost = ModelSearchCost::cost(&cost);
    let mut delta = f64::INFINITY;
    let mut iteration = 0;

    while cfg.stop_condition.should_continue(iteration, delta) {
        iteration += 1;
        info!("Joint optimisation round {iteration}");

        cost = optimise_model(cost, cfg)?;

        cost = BranchOptimiser::with_stop_condition(cost, cfg.stop_condition)
            .run()?
            .cost;

        let new_cost = ModelSearchCost::cost(&cost);
        delta = new_cost - curr_cost;
        curr_cost = new_cost;
        info!("Round {iteration} finished: log-likelihood {curr_cost}, improvement {delta}");
    }

    Ok(cost)
}

fn optimise_cost<C>(cost: C, cfg: &Config) -> Result<C>
where
    C: ModelSearchCost + TreeSearchCost + Display + Clone,
{
    if cfg.optimise_branch_lengths {
        optimise_model_and_branch_lengths(cost, cfg)
    } else {
        optimise_model(cost, cfg)
    }
}

macro_rules! extract_result {
    ($cost:expr) => {{
        let cost = $cost;
        let params: Vec<f64> = (0..cost.param_count()).map(|i| cost.param(i)).collect();
        let freqs = cost.freqs().clone();
        (
            ModelSearchCost::cost(&cost),
            params,
            freqs,
            cost.tree().clone(),
        )
    }};
}

/// Like [`extract_result!`], but reports the atomic TKF92 parameters
/// (`lambda`, `mu`, `r`) instead of the optimiser coordinates
/// (`ratio`, `rate`, `r`).
macro_rules! extract_transducer_result {
    ($cost:expr) => {{
        let cost = $cost;
        let model_params = cost.model().params();
        let params = vec![model_params.lambda(), model_params.mu(), model_params.r()];
        let freqs = cost.freqs().clone();
        (
            ModelSearchCost::cost(&cost),
            params,
            freqs,
            cost.tree().clone(),
        )
    }};
}

/// Like [`extract_result!`], but reports the atomic H20 parameters
/// (`lambda`, `mu`, `x`, `y`).
macro_rules! extract_h20_result {
    ($cost:expr) => {{
        let cost = $cost;
        let model_params = cost.model().params();
        let params = vec![
            model_params.lambda(),
            model_params.mu(),
            model_params.x(),
            model_params.y(),
        ];
        let freqs = cost.freqs().clone();
        (
            ModelSearchCost::cost(&cost),
            params,
            freqs,
            cost.tree().clone(),
        )
    }};
}

macro_rules! run_model_search {
    ($extract:ident, $macro:ident, $cfg:expr, $info:expr) => {
        match $cfg.model {
            SubstModelId::JC69 => $extract!($macro!(JC69, $cfg, $info)),
            SubstModelId::K80 => $extract!($macro!(K80, $cfg, $info)),
            SubstModelId::HKY => $extract!($macro!(HKY, $cfg, $info)),
            SubstModelId::TN93 => $extract!($macro!(TN93, $cfg, $info)),
            SubstModelId::GTR => $extract!($macro!(GTR, $cfg, $info)),
            SubstModelId::WAG => $extract!($macro!(WAG, $cfg, $info)),
            SubstModelId::HIVB => $extract!($macro!(HIVB, $cfg, $info)),
            SubstModelId::BLOSUM => $extract!($macro!(BLOSUM, $cfg, $info)),
            SubstModelId::NONE => {
                unreachable!("Model::NONE is only valid for TKF91, TKF92 and the TKF92 transducers")
            }
        }
    };
}

macro_rules! pip_optimisation {
    ($model:ty, $cfg:expr, $info:expr) => {{
        let cost = PIPCostBuilder::new(PIPModel::<$model>::default(), $info).build()?;
        optimise_cost(cost, $cfg)?
    }};
}

macro_rules! tkf91_optimisation {
    ($model:ty, $cfg:expr, $info:expr) => {{
        let cost = TKFCostBuilder::new(
            SubstModel::<$model>::default(),
            TKF91IndelModel::default(),
            $info,
        )
        .build()?;
        optimise_cost(cost, $cfg)?
    }};
}

macro_rules! tkf92_optimisation {
    ($model:ty, $cfg:expr, $info:expr) => {{
        let cost = TKFCostBuilder::new(
            SubstModel::<$model>::default(),
            TKF92IndelModel::default(),
            $info,
        )
        .build()?;
        optimise_cost(cost, $cfg)?
    }};
}

macro_rules! tkf_transducer_optimisation_with {
    ($factory:ident, $model:ty, $cfg:expr, $info:expr) => {{
        let cost = TransducerCostBuilder::new($factory(), SubstModel::<$model>::default(), $info)
            .build()?;
        optimise_cost(cost, $cfg)?
    }};
}

macro_rules! tkf_transducer_optimisation {
    ($model:ty, $cfg:expr, $info:expr) => {{
        tkf_transducer_optimisation_with!(tkf92_transducer, $model, $cfg, $info)
    }};
}

macro_rules! alifritz_optimisation {
    ($model:ty, $cfg:expr, $info:expr) => {{
        tkf_transducer_optimisation_with!(alifritz_transducer, $model, $cfg, $info)
    }};
}

macro_rules! no_root_prior_tkf_optimisation {
    ($model:ty, $cfg:expr, $info:expr) => {{
        tkf_transducer_optimisation_with!(no_root_prior_tkf_transducer, $model, $cfg, $info)
    }};
}

macro_rules! h20_optimisation {
    ($model:ty, $cfg:expr, $info:expr) => {{
        tkf_transducer_optimisation_with!(h20_model, $model, $cfg, $info)
    }};
}

macro_rules! subst_optimisation {
    ($model:ty, $cfg:expr, $info:expr) => {{
        let cost = SubstitutionCostBuilder::new(SubstModel::<$model>::default(), $info).build()?;
        optimise_cost(cost, $cfg)?
    }};
}

macro_rules! tkf91_indel_optimisation {
    ($cfg:expr, $info:expr) => {{
        let cost = TKFIndelCostBuilder::new(TKF91IndelModel::default(), $info).build();
        optimise_cost(cost, $cfg)?
    }};
}

macro_rules! tkf92_indel_optimisation {
    ($cfg:expr, $info:expr) => {{
        let cost = TKFIndelCostBuilder::new(TKF92IndelModel::default(), $info).build();
        optimise_cost(cost, $cfg)?
    }};
}

macro_rules! tkf_transducer_indel_optimisation {
    ($factory:ident, $cfg:expr, $info:expr) => {{
        let cost = TransducerIndelCostBuilder::new($factory(), $info).build();
        optimise_cost(cost, $cfg)?
    }};
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = Config::setup(cli)?;

    info!("Starting model parameter search on a fixed tree.");
    info!("Input sequences: {}", cfg.seq_file.display());
    info!("Input tree: {}", cfg.input_tree.display());
    if cfg.optimise_branch_lengths {
        info!(
            "Branch-length optimisation enabled (stopping condition: {}).",
            cfg.stop_condition
        );
    } else {
        info!("Branch-length optimisation disabled; optimising model parameters only.");
    }

    let mut rng = DefaultGenerator::new(cfg.prng_seed.unwrap_or_else(|| cfg.timestamp.as_u64()));

    let (log_likelihood, params, freqs, final_tree) = match cfg.gap_handling {
        Gap::TKF91
        | Gap::TKF92
        | Gap::TkfTransducer
        | Gap::Alifritz
        | Gap::NoRootPriorTkf
        | Gap::H20 => {
            let info = PhyloInfoBuilder::new(&cfg.seq_file)
                .tree_file(Some(&cfg.input_tree))
                .build_with_ancestors_w_rng(&mut rng)
                .context("Failed to build PhyloInfo with ancestors for TKF model")?;

            match cfg.gap_handling {
                Gap::TKF91 => {
                    if matches!(cfg.model, SubstModelId::NONE) {
                        extract_result!(tkf91_indel_optimisation!(&cfg, info.clone()))
                    } else {
                        run_model_search!(extract_result, tkf91_optimisation, &cfg, info.clone())
                    }
                }
                Gap::TKF92 => {
                    if matches!(cfg.model, SubstModelId::NONE) {
                        extract_result!(tkf92_indel_optimisation!(&cfg, info.clone()))
                    } else {
                        run_model_search!(extract_result, tkf92_optimisation, &cfg, info.clone())
                    }
                }
                Gap::TkfTransducer => {
                    if matches!(cfg.model, SubstModelId::NONE) {
                        extract_transducer_result!(tkf_transducer_indel_optimisation!(
                            tkf92_transducer,
                            &cfg,
                            info.clone()
                        ))
                    } else {
                        run_model_search!(
                            extract_transducer_result,
                            tkf_transducer_optimisation,
                            &cfg,
                            info.clone()
                        )
                    }
                }
                Gap::Alifritz => {
                    if matches!(cfg.model, SubstModelId::NONE) {
                        extract_transducer_result!(tkf_transducer_indel_optimisation!(
                            alifritz_transducer,
                            &cfg,
                            info.clone()
                        ))
                    } else {
                        run_model_search!(
                            extract_transducer_result,
                            alifritz_optimisation,
                            &cfg,
                            info.clone()
                        )
                    }
                }
                Gap::NoRootPriorTkf => {
                    if matches!(cfg.model, SubstModelId::NONE) {
                        extract_transducer_result!(tkf_transducer_indel_optimisation!(
                            no_root_prior_tkf_transducer,
                            &cfg,
                            info.clone()
                        ))
                    } else {
                        run_model_search!(
                            extract_transducer_result,
                            no_root_prior_tkf_optimisation,
                            &cfg,
                            info.clone()
                        )
                    }
                }
                Gap::H20 => {
                    if matches!(cfg.model, SubstModelId::NONE) {
                        extract_h20_result!(tkf_transducer_indel_optimisation!(
                            h20_model,
                            &cfg,
                            info.clone()
                        ))
                    } else {
                        run_model_search!(extract_h20_result, h20_optimisation, &cfg, info.clone())
                    }
                }
                _ => unreachable!(),
            }
        }
        Gap::PIP | Gap::Missing => {
            if matches!(cfg.model, SubstModelId::NONE) {
                anyhow::bail!(
                    "Model::NONE is only compatible with TKF91, TKF92 and the TKF92/H20 transducers"
                );
            }
            let info = PhyloInfoBuilder::new(&cfg.seq_file)
                .tree_file(Some(&cfg.input_tree))
                .build_w_rng(&mut rng)
                .context("Failed to build PhyloInfo for PIP/Substitution model")?;

            match cfg.gap_handling {
                Gap::PIP => run_model_search!(extract_result, pip_optimisation, &cfg, info.clone()),
                Gap::Missing => {
                    run_model_search!(extract_result, subst_optimisation, &cfg, info.clone())
                }
                _ => unreachable!(),
            }
        }
    };

    info!("Optimization complete.");
    info!("Final log-likelihood: {}", log_likelihood);

    if cfg.optimise_branch_lengths {
        let newick = format!("{}\n", final_tree.to_newick());
        std::fs::write(&cfg.out_tree, newick).context("Failed to write optimised tree")?;
        info!("Saved optimised tree to {}", cfg.out_tree.display());
    }

    let mut out_logl =
        File::create(&cfg.out_logl).context("Failed to create log-likelihood file")?;
    writeln!(out_logl, "{}", log_likelihood).context("Failed to write log-likelihood to file")?;

    #[derive(Serialize)]
    struct ParamsOutput {
        params: Vec<f64>,
        freqs: Vec<f64>,
    }
    let params_output = ParamsOutput {
        params,
        freqs: freqs.iter().cloned().collect(),
    };
    let mut out_params = File::create(&cfg.out_params).context("Failed to create params file")?;
    serde_json::to_writer_pretty(&mut out_params, &params_output)
        .context("Failed to write params to file")?;

    Ok(())
}
