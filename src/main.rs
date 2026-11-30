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
use phyne::tkf_model::{TKF91IndelModel, TKF92IndelModel, TKFCostBuilder, TKFIndelCostBuilder};

mod cli;
use crate::cli::{Cli, Config, GapHandling as Gap, SubstModelId};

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
        info!(
            "Joint optimisation round {}/{}",
            iteration,
            cfg.max_iterations.get()
        );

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

macro_rules! run_model_search {
    ($macro:ident, $cfg:expr, $info:expr) => {
        match $cfg.model {
            SubstModelId::JC69 => extract_result!($macro!(JC69, $cfg, $info)),
            SubstModelId::K80 => extract_result!($macro!(K80, $cfg, $info)),
            SubstModelId::HKY => extract_result!($macro!(HKY, $cfg, $info)),
            SubstModelId::TN93 => extract_result!($macro!(TN93, $cfg, $info)),
            SubstModelId::GTR => extract_result!($macro!(GTR, $cfg, $info)),
            SubstModelId::WAG => extract_result!($macro!(WAG, $cfg, $info)),
            SubstModelId::HIVB => extract_result!($macro!(HIVB, $cfg, $info)),
            SubstModelId::BLOSUM => extract_result!($macro!(BLOSUM, $cfg, $info)),
            SubstModelId::NONE => unreachable!("Model::NONE is only valid for TKF91/TKF92"),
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

fn main() -> Result<()> {
    let cli = Cli::parse();
    let cfg = Config::setup(cli)?;

    info!("Starting model parameter search on a fixed tree.");
    info!("Input sequences: {}", cfg.seq_file.display());
    info!("Input tree: {}", cfg.input_tree.display());
    if cfg.optimise_branch_lengths {
        info!(
            "Branch-length optimisation enabled (max {} alternating rounds).",
            cfg.max_iterations
        );
    } else {
        info!("Branch-length optimisation disabled; optimising model parameters only.");
    }

    let mut rng = DefaultGenerator::new(cfg.prng_seed.unwrap_or_else(|| cfg.timestamp.as_u64()));

    let (log_likelihood, params, freqs, final_tree) = match cfg.gap_handling {
        Gap::TKF91 | Gap::TKF92 => {
            let info = PhyloInfoBuilder::new(&cfg.seq_file)
                .tree_file(Some(&cfg.input_tree))
                .build_with_ancestors_w_rng(&mut rng)
                .context("Failed to build PhyloInfo with ancestors for TKF model")?;

            match cfg.gap_handling {
                Gap::TKF91 => {
                    if matches!(cfg.model, SubstModelId::NONE) {
                        extract_result!(tkf91_indel_optimisation!(&cfg, info.clone()))
                    } else {
                        run_model_search!(tkf91_optimisation, &cfg, info.clone())
                    }
                }
                Gap::TKF92 => {
                    if matches!(cfg.model, SubstModelId::NONE) {
                        extract_result!(tkf92_indel_optimisation!(&cfg, info.clone()))
                    } else {
                        run_model_search!(tkf92_optimisation, &cfg, info.clone())
                    }
                }
                _ => unreachable!(),
            }
        }
        Gap::PIP | Gap::Missing => {
            if matches!(cfg.model, SubstModelId::NONE) {
                anyhow::bail!("Model::NONE is only compatible with TKF91 and TKF92");
            }
            let info = PhyloInfoBuilder::new(&cfg.seq_file)
                .tree_file(Some(&cfg.input_tree))
                .build_w_rng(&mut rng)
                .context("Failed to build PhyloInfo for PIP/Substitution model")?;

            match cfg.gap_handling {
                Gap::PIP => run_model_search!(pip_optimisation, &cfg, info.clone()),
                Gap::Missing => run_model_search!(subst_optimisation, &cfg, info.clone()),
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
