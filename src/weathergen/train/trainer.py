# ruff: noqa: T201

# (C) Copyright 2025 WeatherGenerator contributors.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
#
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
import contextlib
import copy
import logging
import shutil
import time
from math import sqrt
from pathlib import Path

import numpy as np
import torch
import tqdm
from omegaconf import OmegaConf

# FSDP2
from torch.distributed.tensor import DTensor

import weathergen.common.config as config
from weathergen.common.config import Config
from weathergen.datasets.multi_stream_data_sampler import MultiStreamDataSampler
from weathergen.model.ema import EMAModel
from weathergen.model.model_interface import (
    init_model_and_shard,
)
from weathergen.model.utils import apply_fct_to_blocks, set_to_eval
from weathergen.train.collapse_monitor import CollapseMonitor
from weathergen.train.loss_calculator import LossCalculator
from weathergen.train.lr_scheduler import LearningRateScheduler
from weathergen.train.target_and_aux_utils import get_target_aux_calculator
from weathergen.train.trainer_base import TrainerBase
from weathergen.train.utils import (
    TEST,
    TRAIN,
    VAL,
    NoOpGradScaler,
    Stage,
    cfg_keys_to_filter,
    extract_batch_metadata,
    filter_config_by_enabled,
    get_active_stage_config,
    get_batch_size_from_config,
    get_target_idxs_from_cfg,
)
from weathergen.utils.distributed import is_root
from weathergen.utils.performance import NullThroughputTracker, ThroughputTracker, nvtx_range
from weathergen.utils.train_logger import TrainLogger, prepare_losses_for_logging
from weathergen.utils.utils import get_dtype
from weathergen.utils.validation_io import write_output

logger = logging.getLogger(__name__)

KEEP_CHECKPOINT_EVERY_N_MINI_EPOCHS = 16
KEEP_LATEST_N_CHECKPOINTS = 1

# cfg_keys_to_filter = ["losses", "model_input", "target_input"]


class Trainer(TrainerBase):
    def __init__(self, train_logging: Config):
        TrainerBase.__init__(self)

        self.train_logging = train_logging

        self.data_loader: torch.utils.data.DataLoader | None = None
        self.data_loader_validation: torch.utils.data.DataLoader | None = None
        self.dataset: MultiStreamDataSampler | None = None
        self.dataset_val: MultiStreamDataSampler | None = None
        self.device: torch.device = None
        self.ema_model = None
        self.grad_scaler: torch.amp.GradScaler | NoOpGradScaler = NoOpGradScaler()
        self.last_grad_norm = None
        self.loss_calculator: LossCalculator | None = None
        self.loss_calculator_val: LossCalculator | None = None
        self.lr_scheduler: LearningRateScheduler | None = None
        self.istep_of_latest_checkpoint: int | None = None
        self.model = None
        self.model_params = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.t_start: float = 0
        self.target_and_aux_calculators = None
        self.target_and_aux_calculators_val = None
        self.validate_with_ema_cfg = None
        self.validate_with_ema: bool = False
        self.batch_size_per_gpu = -1
        self.batch_size_validation_per_gpu = -1
        self.batch_size_test_per_gpu = -1
        self.collapse_monitor: CollapseMonitor | None = None
        self.perf_tracker: ThroughputTracker | NullThroughputTracker = NullThroughputTracker()
        self.t_training_start: float = 0
        self.training_loop_annotation_context = contextlib.nullcontext

    def get_batch_size_total(self, batch_size_per_gpu) -> int:
        """
        Get total, effective batch size across all DDP ranks
        """
        return self.world_size_original * batch_size_per_gpu

    def init(self, cf: Config, devices):
        # pylint: disable=attribute-defined-outside-init
        self.cf = OmegaConf.merge(
            OmegaConf.create(
                {
                    "latent_noise_kl_weight": 0.0,
                    "latent_noise_gamma": 2.0,
                    "latent_noise_use_additive_noise": False,
                    "latent_noise_deterministic_latents": True,
                    "latent_noise_saturate_encodings": 5,
                }
            ),
            cf,
        )
        cf = self.cf

        self.freeze_modules = cf.get("freeze_modules", "")

        # get training config and remove disabled options (e.g. because of overrides)
        self.training_cfg = cf.get("training_config")
        self.training_cfg = filter_config_by_enabled(self.training_cfg, cfg_keys_to_filter)
        assert len(self.training_cfg.model_input.keys()) != 0, (
            "You probably have no loss term enabled"
        )

        # validation and test configs are training configs, updated by specified keys
        self.validation_cfg = get_active_stage_config(
            self.training_cfg, cf.get("validation_config", {}), cfg_keys_to_filter
        )
        # test cfg is derived from validation cfg with specified keys overwritten
        self.test_cfg = get_active_stage_config(
            self.validation_cfg, cf.get("test_config", {}), cfg_keys_to_filter
        )

        # batch sizes
        self.batch_size_per_gpu = get_batch_size_from_config(self.training_cfg)
        self.batch_size_validation_per_gpu = get_batch_size_from_config(self.validation_cfg)
        self.batch_size_test_per_gpu = get_batch_size_from_config(self.test_cfg)

        for mode, mode_cfg in zip(
            ["training_config", "validation_config", "test_config"],
            [self.training_cfg, self.validation_cfg, self.test_cfg],
            strict=True,
        ):
            config.validate_forecast_policy_and_steps(mode_cfg.get("forecast", {}), mode)

        self.mixed_precision_dtype = get_dtype(cf.mixed_precision_dtype)

        self.devices = devices

        # Get world_size of previous, to be continued run before
        # world_size gets overwritten by current setting during init_ddp()
        self.world_size_original = cf.get("world_size_original", cf.get("world_size", None))
        cf.world_size_original = self.world_size_original

        self.log_grad_norms = cf.train_logging.get("log_grad_norms", False)

        # create output directory
        if is_root():
            config.get_path_results(cf).mkdir(exist_ok=True, parents=True)
            config.get_path_model(cf).mkdir(exist_ok=True, parents=True)

        self.train_logger = TrainLogger(cf, config.get_path_results(self.cf))

        # Initialize collapse monitor for SSL training
        collapse_config = cf.train_logging.get("collapse_monitoring", {})
        self.collapse_monitor = CollapseMonitor(collapse_config, None)  # device set later in run()

        if cf.train_logging.get("track_performance_metrics"):
            self.perf_tracker = ThroughputTracker(
                device=torch.device(self.devices[0]),
                warmup_steps=cf.train_logging.get("performance_tracking_warmup_steps", 2),
                batch_size_per_gpu=self.batch_size_per_gpu,
            )
        if cf.get("profiling", {}).get("nvtx_annotate", False):
            self.training_loop_annotation_context = nvtx_range

    def get_target_aux_calculators(self, mode_cfg):
        """
        Get target_aux_calculators for given mode_cfg
        """

        batch_size = get_batch_size_from_config(mode_cfg)

        # get target_aux calculators for different loss terms
        target_and_aux_calculators = {}
        for loss_name, loss_cfg in mode_cfg.losses.items():
            target_and_aux_calculators[loss_name] = get_target_aux_calculator(
                self.cf, loss_cfg, self.dataset, self.model, self.device, batch_size
            ).to_device(self.device)

        return target_and_aux_calculators

    def _get_forecast_step_chunks(self, output_idxs: list[int], chunk_size: int) -> list[list[int]]:
        """Split the forecast steps into contiguous chunks of at most chunk_size steps."""
        assert chunk_size >= 1, f"forecast.chunk_size must be >= 1, got {chunk_size}."
        return [
            output_idxs[start : start + chunk_size]
            for start in range(0, len(output_idxs), chunk_size)
        ]

    def _process_validation_chunks(
        self,
        batch,
        mode_cfg,
        batch_size,
        mini_epoch,
        bidx,
        targets_and_auxs,
        denormalize_data_fct,
    ):
        """
        Run the rollout in chunks and assemble the predictions for the whole batch.
        """
        forecast_cfg = mode_cfg.get("forecast", {})

        output_idxs = batch.get_output_idxs()
        chunk_size = forecast_cfg.get("chunk_size", len(output_idxs))
        chunks = self._get_forecast_step_chunks(output_idxs, chunk_size)

        num_samples_write = mode_cfg.get("output", {}).get("num_samples", 0) * batch_size

        # inital data for forecast stepping
        forecast_chunk = batch.get_source_samples()

        # move required data to device
        batch.set_device(self.device)
        batch.to_device_input_chunk()

        # process chunk-by-chunk
        for chunk in chunks:
            # move chunk to device
            batch.to_device_output_chunk(chunk)

            # model forward
            if self.ema_model is None:
                forecast_chunk = self.model(
                    self.model_params,
                    forecast_chunk,
                    chunk,
                )
            else:
                forecast_chunk = self.ema_model.forward_eval(
                    self.model_params,
                    forecast_chunk,
                    chunk,
                )
            logger.info(f"Chunked inference: processed chunk: {chunk}")

            if bidx < num_samples_write:
                # write output incrementally
                write_output(
                    self.cf,
                    mode_cfg,
                    batch_size,
                    mini_epoch,
                    bidx,
                    denormalize_data_fct,
                    batch,
                    forecast_chunk,
                    targets_and_auxs,
                    True,
                )

            forecast_chunk.physical.clear()
            forecast_chunk.latent = [forecast_chunk.latent[-1]]
            # clear chunk from device
            batch.del_output_chunk_coordinates(chunk)

    def inference(self, cf, devices, run_id_contd, mini_epoch_contd):
        # general initalization
        self.init(cf, devices)

        cf = self.cf
        device_type = torch.accelerator.current_accelerator()
        self.device = torch.device(f"{device_type}:{cf.local_rank}")
        self.ema_model = None

        # create data loader
        # only one needed since we only run the validation code path
        self.dataset = MultiStreamDataSampler(
            cf,
            self.test_cfg,
            stage=TEST,
        )
        self.dataset_val = self.dataset

        # make sure number of loaders does not exceed requested samples
        loader_num_workers = min(
            self.test_cfg.samples_per_mini_epoch, cf.data_loading.get("num_workers_validation", 0)
        )
        loader_params = {
            "batch_size": None,
            "batch_sampler": None,
            "shuffle": False,
            "num_workers": loader_num_workers,
            "pin_memory": cf.data_loading.get("memory_pinning", False),
            "persistent_workers": cf.data_loading.get("persistent_workers", False),
        }
        self.data_loader_validation = torch.utils.data.DataLoader(
            self.dataset, **loader_params, sampler=None
        )

        self.model, self.model_params = init_model_and_shard(
            cf,
            self.dataset,
            run_id_contd,
            mini_epoch_contd,
            self.test_cfg.training_mode,
            devices[0],
            cf.with_ddp,
            cf.with_fsdp,
        )

        # get target_aux calculators for different loss terms
        self.target_and_aux_calculators_val = self.get_target_aux_calculators(self.test_cfg)

        self.loss_calculator_val = LossCalculator(cf, self.test_cfg, VAL, device=self.devices[0])

        if is_root():
            config.save(self.cf, config.checkpoint_name(0))

        logger.info(f"Starting inference with id: {self.cf.general.run_id}.")

        # inference validation set
        self.validate(0, self.test_cfg, self.batch_size_test_per_gpu)
        logger.info(f"Finished inference run with id: {cf.general.run_id}")

        # Without this, NCCL's heartbeat monitor keeps polling a TCPStore whose server has
        # already gone away, and the ranks never exit.
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def run(self, cf, devices, run_id_contd=None, mini_epoch_contd=None):
        # general initalization
        self.init(cf, devices)
        cf = self.cf

        device_type = torch.accelerator.current_accelerator()
        self.device = torch.device(f"{device_type}:{cf.local_rank}")

        # Update collapse monitor device
        self.collapse_monitor.device = self.device

        # create data loaders
        self.dataset = MultiStreamDataSampler(cf, self.training_cfg, stage=TRAIN)
        self.dataset_val = MultiStreamDataSampler(cf, self.validation_cfg, stage=VAL)

        loader_params = {
            "batch_size": None,
            "batch_sampler": None,
            "shuffle": False,
            "num_workers": cf.data_loading.num_workers,
        }
        self.data_loader = torch.utils.data.DataLoader(self.dataset, **loader_params, sampler=None)
        self.data_loader_validation = torch.utils.data.DataLoader(
            self.dataset_val, **loader_params, sampler=None
        )

        self.model, self.model_params = init_model_and_shard(
            cf,
            self.dataset,
            run_id_contd,
            mini_epoch_contd,
            self.training_cfg.training_mode,
            devices[0],
            cf.with_ddp,
            cf.with_fsdp,
        )

        validate_with_ema_cfg = self.validation_cfg.get("validate_with_ema")
        if validate_with_ema_cfg is not None:
            # if the config is specified and enabled not specified, then assume it is to be used
            self.validate_with_ema = validate_with_ema_cfg.get("enabled", True)
        else:
            self.validate_with_ema = False
        self.ema_model = None
        if self.validate_with_ema:
            meta_ema_model, _ = init_model_and_shard(
                cf,
                self.dataset,
                run_id_contd,
                mini_epoch_contd,
                cf.training_config.training_mode,
                devices[0],
                cf.with_ddp,
                cf.with_fsdp,
            )
            self.ema_model = EMAModel(
                self.model,
                meta_ema_model,
                halflife_steps=validate_with_ema_cfg.get("ema_halflife_in_thousands", 1e-3),
                rampup_ratio=validate_with_ema_cfg.get("ema_ramp_up_ratio", 0.09),
                is_model_sharded=(cf.with_ddp and cf.with_fsdp),
            )

        # get target_aux calculators for different loss terms
        self.target_and_aux_calculators = self.get_target_aux_calculators(self.training_cfg)
        self.target_and_aux_calculators_val = self.get_target_aux_calculators(self.validation_cfg)

        # if with_fsdp then parameter count is unreliable
        if is_root():
            # ddp-wrapped model does not expose this function
            if not cf.with_ddp:
                self.model.print_num_parameters()

        # https://www.cs.princeton.edu/~smalladi/blog/2024/01/22/SDEs-ScalingRules/
        # aiming for beta1=0.9 and beta2=0.95 following the MAE paper
        # https://arxiv.org/pdf/2111.06377
        kappa = self.get_batch_size_total(self.batch_size_per_gpu)
        # aiming for beta1 = 0.9 at one node, ie kappa=B=4
        beta1 = max(0.5, 1.0 - kappa * (1.0 - self.training_cfg.optimizer.adamw.beta1))
        # aiming for beta2 = 0.95 at one node, ie B=4
        beta2 = max(0.9, 1.0 - kappa * (1.0 - self.training_cfg.optimizer.adamw.beta2))
        eps = self.training_cfg.optimizer.adamw.get("eps", 2e-08) / np.sqrt(kappa)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.training_cfg.learning_rate_scheduling.lr_start,
            weight_decay=self.training_cfg.optimizer.weight_decay,
            betas=(beta1, beta2),
            eps=eps,
            fused=True,
        )
        if cf.get("training_config").get("optimizer").get("grad_scaling", True):
            self.grad_scaler = torch.amp.GradScaler("cuda")
        assert len(self.dataset) > 0, f"No data found in {self.dataset}"

        # lr is updated after each batch so account for this
        # TODO: conf should be read-only, do not modify the conf in flight
        len_ds = len(self.dataset)
        lr_steps = int((len_ds * self.training_cfg.num_mini_epochs) / self.batch_size_per_gpu)
        self.lr_scheduler = LearningRateScheduler(
            self.optimizer,
            self.batch_size_per_gpu,
            cf.world_size,
            cf.general.istep,
            lr_steps,
            self.training_cfg.learning_rate_scheduling,
        )

        if self.cf.general.istep > 0 and is_root():
            logger.info(f"Continuing run with learning rate: {self.lr_scheduler.get_lr()}")

        # Instantiate loss calculator modules to compute losses
        self.loss_calculator = LossCalculator(cf, self.training_cfg, TRAIN, device=self.device)
        val_cfg = self.validation_cfg
        self.loss_calculator_val = LossCalculator(cf, val_cfg, VAL, device=self.device)

        # recover mini_epoch when continuing run
        if self.world_size_original is None:
            mini_epoch_base = int(self.cf.general.istep / len(self.data_loader))
        else:
            len_per_rank = (
                max(1, len(self.dataset) // (self.world_size_original * self.batch_size_per_gpu))
            ) * self.batch_size_per_gpu
            mini_epoch_base = int(
                self.cf.general.istep
                / (
                    min(len_per_rank, self.training_cfg.samples_per_mini_epoch)
                    * self.world_size_original
                )
            )

        if is_root():
            config.save(self.cf, None)
            logger.info(config.format_cf(self.cf))

        # run validation before training if requested
        self.validate_before_training()

        # training loop
        self.t_training_start = time.time()

        keep_checkpoint_every_n_mini_epochs = self.train_logging.get(
            "keep_checkpoint_every_n_mini_epochs", KEEP_CHECKPOINT_EVERY_N_MINI_EPOCHS
        )
        for mini_epoch in range(mini_epoch_base, self.training_cfg.num_mini_epochs):
            if is_root():
                logger.info(
                    f"Mini_epoch {mini_epoch} of {self.training_cfg.num_mini_epochs}: train."
                )
            self.train(mini_epoch)

            if is_root():
                logger.info(
                    f"Mini_epoch {mini_epoch} of {self.training_cfg.num_mini_epochs}: validate."
                )
            self.validate(mini_epoch, self.validation_cfg, self.batch_size_validation_per_gpu)

            if (mini_epoch + 1) % keep_checkpoint_every_n_mini_epochs == 0:
                if is_root():
                    logger.info(
                        f"Mini_epoch {mini_epoch} of {self.training_cfg.num_mini_epochs}:"
                        " save_model."
                    )
                self.save_model(config.checkpoint_name(mini_epoch))

        if mini_epoch_base < self.training_cfg.num_mini_epochs:
            last_mini_epoch = self.training_cfg.num_mini_epochs - 1
            if (last_mini_epoch + 1) % keep_checkpoint_every_n_mini_epochs != 0:
                self.save_model(config.checkpoint_name(last_mini_epoch))
            if self.istep_of_latest_checkpoint != self.cf.general.istep:
                self.save_model(config.checkpoint_name(-1), last_mini_epoch=True)

        # Without this, NCCL's heartbeat monitor keeps polling a TCPStore whose server has
        # already gone away, and the ranks never exit.
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

    def validate_before_training(self):
        """
        Perform validation before training (eg. to check validation pipeline or data normalization)
        if config parameters are set accordingly
        """

        # validate once at the beginning as reference
        if self.validation_cfg.get("validate_before_training", None) is not None:
            validate_before_training = self.validation_cfg.get("validate_before_training")
            batch_size = self.batch_size_validation_per_gpu
            if type(validate_before_training) is bool:
                if validate_before_training:
                    self.validate(-1, self.validation_cfg, batch_size)
            elif type(validate_before_training) is int:
                if validate_before_training > 0:
                    cfg = copy.deepcopy(self.validation_cfg)
                    cfg.samples_per_mini_epoch = validate_before_training
                    self.validate(-1, cfg, batch_size)
            else:
                assert False, "validate_before_training must be integer or boolean."

    def train(self, mini_epoch):
        """
        Perform training for one epoch
        """

        cf = self.cf
        self.model.train()

        apply_fct_to_blocks(self.model, cf.freeze_modules, set_to_eval)

        dataset_iter = iter(self.data_loader)

        self.optimizer.zero_grad()

        # training loop
        self.t_start = time.time()
        for bidx, batch in enumerate(dataset_iter):
            with self.training_loop_annotation_context(f"batch_{bidx}"):
                if cf.data_loading.get("memory_pinning", False):
                    # pin memory for faster CPU-GPU transfer
                    batch = batch.pin_memory()

                batch.to_device(self.device)

                with torch.autocast(
                    device_type=f"cuda:{cf.local_rank}",
                    dtype=self.mixed_precision_dtype,
                    enabled=cf.with_mixed_precision,
                ):
                    preds = self.model(
                        model_params=self.model_params,
                        batch=batch.get_source_samples(),
                        forecast_steps=batch.get_output_idxs(),
                    )

                    targets_and_auxs = {}
                    for loss_name, target_aux in self.target_and_aux_calculators.items():
                        # find targets for this target-aux calculator
                        target_idxs = get_target_idxs_from_cfg(self.training_cfg, loss_name)
                        # apply target-aux calculator
                        targets_and_auxs[loss_name] = target_aux.compute(
                            self.cf.general.istep,
                            batch.get_target_samples(target_idxs),
                            self.model_params,
                            self.model,
                        )

                loss = self.loss_calculator.compute_loss(
                    preds=preds,
                    targets_and_aux=targets_and_auxs,
                    metadata=extract_batch_metadata(batch),
                )

                # TODO re-enable this, need to think on how to make it compatible with
                # student-teacher training
                # if cf.latent_noise_kl_weight > 0.0:
                #     kl = torch.cat([posterior.kl() for posterior in output.latent["posteriors"]])
                #     loss_values.loss += cf.latent_noise_kl_weight * kl.mean()

                [
                    target_aux.update_state_pre_backward(self.cf.general.istep, batch, self.model)
                    for _, target_aux in self.target_and_aux_calculators.items()
                ]
                [
                    target_aux.update_state_pre_backward(self.cf.general.istep, batch, self.model)
                    for _, target_aux in self.target_and_aux_calculators_val.items()
                ]

                # backward pass
                self.optimizer.zero_grad()
                self.grad_scaler.scale(loss).backward()

                # gradient clipping
                self.grad_scaler.unscale_(self.optimizer)
                total_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), max_norm=self.training_cfg.optimizer.grad_clip
                )

                # log gradient norms
                if self.log_grad_norms:
                    if bidx % self.train_logging.terminal == 0:
                        self.last_grad_norm = self._get_tensor_item(total_norm)
                    if bidx % self.train_logging.metrics == 0:
                        self._log_instant_grad_norms(TRAIN)

                # optimizer step
                self.grad_scaler.step(self.optimizer)
                self.grad_scaler.update()

                # update learning rate
                self.lr_scheduler.step()

                batch_size_total = self.get_batch_size_total(self.batch_size_per_gpu)
                step = batch_size_total * self.cf.general.istep

                [
                    target_aux.update_state_post_opt_step(step, batch, self.model)
                    for _, target_aux in self.target_and_aux_calculators.items()
                ]
                [
                    target_aux.update_state_post_opt_step(step, batch, self.model)
                    for _, target_aux in self.target_and_aux_calculators_val.items()
                ]

            # EMA update
            if self.validate_with_ema:
                self.ema_model.update(self.cf.general.istep * batch_size_total, batch_size_total)

            self.perf_tracker.step(
                batch,
                self.cf.general.istep,
                log_fn=lambda m: self.train_logger.log_metrics(
                    TRAIN, m, step=self.cf.general.istep
                ),
            )
            # Compute collapse monitoring metrics
            if self.collapse_monitor.should_compute(self.cf.general.istep):
                self.collapse_monitor._compute_collapse_metrics(
                    self.cf,
                    batch_size_total,
                    self.target_and_aux_calculators,
                    preds,
                    targets_and_auxs,
                )

            self._log_terminal(bidx, mini_epoch, TRAIN)
            if bidx % self.train_logging.metrics == 0:
                self._log(TRAIN)
                # Log collapse metrics
                if self.collapse_monitor.should_log(self.cf.general.istep):
                    self._log_collapse_metrics(TRAIN)

            self.cf.general.istep += 1

            # save model checkpoint (with designation _latest)
            if self.cf.general.istep % self.train_logging.checkpoint == 0:
                self.save_model(config.checkpoint_name(-1))

        self.dataset.advance()

    def validate(self, mini_epoch, mode_cfg, batch_size):
        """
        Perform validation / test computation as specified by mode_cfg
        """

        cf = self.cf
        self.model.eval()

        dataset_val_iter = iter(self.data_loader_validation)
        # denormalization function for data
        denormalize_data_fct = (
            (lambda x0, x1: x1)
            if mode_cfg.get("output", {}).get("normalized_samples", False)
            else self.dataset_val.denormalize_target_channels
        )

        with torch.no_grad():
            # print progress bar but only in interactive mode, i.e. when without ddp
            with tqdm.tqdm(
                total=len(self.data_loader_validation), disable=self.cf.with_ddp
            ) as pbar:
                for bidx, batch in enumerate(dataset_val_iter):
                    # in chunked inference the data is pushed to the device also in chunks
                    if mode_cfg.forecast.get("chunk_size") is None:
                        batch.to_device(self.device)

                    # evaluate model
                    with torch.autocast(
                        device_type=f"cuda:{cf.local_rank}",
                        dtype=self.mixed_precision_dtype,
                        enabled=cf.with_mixed_precision,
                    ):
                        targets_and_auxs = {}
                        for loss_name, target_aux in self.target_and_aux_calculators_val.items():
                            target_idxs = get_target_idxs_from_cfg(mode_cfg, loss_name)
                            targets_and_auxs[loss_name] = target_aux.compute(
                                self.cf.general.istep,
                                batch.get_target_samples(target_idxs),
                                self.model_params,
                                self.model,
                            )

                        # standard validation/inference
                        if mode_cfg.forecast.get("chunk_size") is None:
                            if self.ema_model is None:
                                preds = self.model(
                                    self.model_params,
                                    batch.get_source_samples(),
                                    batch.get_output_idxs(),
                                )
                            else:
                                preds = self.ema_model.forward_eval(
                                    self.model_params,
                                    batch.get_source_samples(),
                                    batch.get_output_idxs(),
                                )

                        # chunked model evaluation across forceast steps (for inference)
                        else:
                            self._process_validation_chunks(
                                batch,
                                mode_cfg,
                                batch_size,
                                mini_epoch,
                                bidx,
                                targets_and_auxs,
                                denormalize_data_fct,
                            )

                    # compute validation loss and write output if not in chunked inference mode
                    # where no loss is computed and writing is done per chunk
                    if mode_cfg.forecast.get("chunk_size") is None:
                        # compute validation loss
                        _ = self.loss_calculator_val.compute_loss(
                            preds=preds,
                            targets_and_aux=targets_and_auxs,
                            metadata=extract_batch_metadata(batch),
                        )

                        # write output
                        num_samples_write = (
                            mode_cfg.get("output", {}).get("num_samples", 0) * batch_size
                        )
                        if bidx < num_samples_write:
                            write_output(
                                self.cf,
                                mode_cfg,
                                batch_size,
                                mini_epoch,
                                bidx,
                                denormalize_data_fct,
                                batch,
                                preds,
                                targets_and_auxs,
                                mode_cfg.forecast.get("chunk_size") is not None,
                            )

                    pbar.update(batch_size)

                    if (bidx * batch_size) > mode_cfg.samples_per_mini_epoch:
                        break

                if mode_cfg.forecast.get("chunk_size") is None:
                    self._log_terminal(0, mini_epoch, VAL)
                    self._log(VAL)

        # avoid that there is a systematic bias in the validation subset
        self.dataset_val.advance()

    def _get_full_model_state_dict(self):
        maybe_sharded_sd = (
            self.model.state_dict() if self.ema_model is None else self.ema_model.state_dict()
        )
        if self.cf.with_ddp and self.cf.with_fsdp:
            cpu_state_dict = {}
            for param_name, sharded_param in maybe_sharded_sd.items():
                full_param = sharded_param.full_tensor()
                if is_root():
                    cpu_state_dict[param_name] = full_param.cpu()
                else:
                    del full_param
            return cpu_state_dict
        else:
            return maybe_sharded_sd

    def _get_full_optimizer_state_dict(self):
        is_rank_zero = is_root()
        sharded_sd = self.optimizer.state_dict()
        sharded_state = sharded_sd["state"]
        full_state = {}
        for group_id, sharded_group in sharded_state.items():
            group_state = {}
            for attr, sharded_tensor in sharded_group.items():
                if isinstance(sharded_tensor, DTensor):
                    # "exp_avg" in AdamW is `DTensor`
                    full_tensor = sharded_tensor.full_tensor()
                else:
                    # "step" in AdamW is plain tensor
                    full_tensor = sharded_tensor
                if is_rank_zero:
                    group_state[attr] = full_tensor.cpu()
                else:
                    del full_tensor
            if is_rank_zero:
                full_state[group_id] = group_state
            else:
                del group_state
        if is_rank_zero:
            return {
                "param_groups": sharded_sd["param_groups"],
                "state": full_state,
            }
        else:
            return {}

    def save_model(self, checkpoint: str, name=None, last_mini_epoch: bool = False):
        """
        Saves the model, with its config, as the checkpoint of the given name.

        The full state dict is gathered and written to a temporary file, which then replaces the
        checkpoint in a single move, so an interrupted save never leaves a partly written
        checkpoint behind. With last_mini_epoch, nothing is gathered: the checkpoint kept at the
        end of the last mini-epoch is copied instead. Before `latest` is replaced, the older
        rolling checkpoints move one place back.
        """
        latest = config.checkpoint_name(-1)
        if checkpoint == latest:
            self.istep_of_latest_checkpoint = self.cf.general.istep
        model_state_dict = None if last_mini_epoch else self._get_full_model_state_dict()

        if is_root():
            run_id = self.cf.general.run_id
            suffix = f"_{name}" if name is not None else ""
            base_path = config.get_path_model(self.cf)
            filename = f"{run_id}_{checkpoint}{suffix}"
            file_out = base_path / f"{filename}.chkpt"
            file_tmp = base_path / f"{filename}_tmp.chkpt"
            if last_mini_epoch:
                last = config.checkpoint_name(self.training_cfg.num_mini_epochs - 1)
                shutil.copyfile(base_path / f"{run_id}_{last}{suffix}.chkpt", file_tmp)
            else:
                torch.save(model_state_dict, file_tmp)
            if checkpoint == latest:
                self._shift_rolling_checkpoints(base_path)
            file_tmp.replace(file_out)
            logger.info(f"Saved model to {file_out}")
            config.save(self.cf, checkpoint)

    def _shift_rolling_checkpoints(self, base_path: Path):
        """
        Move each rolling checkpoint and its config one place back before `_latest` is replaced.

        `_latest` becomes `_latest_2`, `_latest_2` becomes `_latest_3`, and so on, so that
        train_logging.keep_latest_n_checkpoints of them remain and the oldest is overwritten.
        `--mini-epoch -2` loads `_latest_2`, `-3` loads `_latest_3`.
        """
        run_id = self.cf.general.run_id
        keep_latest_n_checkpoints = self.train_logging.get(
            "keep_latest_n_checkpoints", KEEP_LATEST_N_CHECKPOINTS
        )

        def files(n: int) -> tuple[Path, Path]:
            checkpoint = config.checkpoint_name(-n)
            return (
                base_path / f"{run_id}_{checkpoint}.chkpt",
                base_path / config.model_config_file_name(run_id, checkpoint),
            )

        for n in range(keep_latest_n_checkpoints, 1, -1):
            for newer_file, older_file in zip(files(n - 1), files(n), strict=True):
                if newer_file.exists():
                    newer_file.replace(older_file)

    def _log(self, stage: Stage):
        """
        Logs training or validation metrics.

        Args:
            stage: Stage Is it's VAL, logs are treated as validation logs.
                        If TRAIN, logs are treated as training logs

        Notes:
            - This method only executes logging on the main process (rank 0).
            - After logging, historical loss and standard deviation records are cleared.
        """
        loss_calculator = self.loss_calculator_val if stage == VAL else self.loss_calculator
        avg_loss, losses_all, stddev_all = prepare_losses_for_logging(
            loss_calculator.loss_hist,
            loss_calculator.losses_unweighted_hist,
            loss_calculator.stddev_unweighted_hist,
        )

        samples = self.cf.general.istep * self.get_batch_size_total(self.batch_size_per_gpu)

        if is_root():
            # plain logger
            if stage == VAL:
                self.train_logger.add_logs(stage, samples, losses_all, stddev_all)

            elif self.cf.general.istep >= 0:
                elapsed_time = time.time() - self.t_training_start
                self.train_logger.add_logs(
                    stage,
                    samples,
                    losses_all,
                    stddev_all,
                    avg_loss=avg_loss,
                    lr=self.lr_scheduler.get_lr(),
                    elapsed_training_time_seconds=elapsed_time,
                )

        loss_calculator.loss_hist = []
        loss_calculator.losses_unweighted_hist = []
        loss_calculator.stddev_unweighted_hist = []

    def _get_tensor_item(self, tensor):
        """
        When using FSDP2, tensor is a DTensor and we need full_tensor().item() instead of .item(),
        see here: https://gist.github.com/Kai-46/a9835ef3f36e76d06afee6c11f388144
        """
        return tensor.full_tensor().item() if isinstance(tensor, DTensor) else tensor.item()

    def _log_instant_grad_norms(self, stage: Stage):
        """
        Log instantaneous grad norms, we do not average because of the cost and because we want to
        measure the actual values.
        """
        grad_norms = {"grad_norm.total": self.last_grad_norm}
        for name, param in self.model.named_parameters():
            if param.grad is not None:
                grad_norms["grad_norm." + name] = self._get_tensor_item(
                    param.grad.norm() / sqrt(param.numel())
                )

        if is_root():
            self.train_logger.log_metrics(stage, grad_norms)

    def _log_terminal(self, bidx: int, mini_epoch: int, stage: Stage):
        print_freq = self.train_logging.terminal
        if bidx % print_freq == 0 and bidx > 0 or stage == VAL:
            # compute from last iteration
            loss_calculator = self.loss_calculator_val if stage == VAL else self.loss_calculator
            avg_loss, losses_all, _ = prepare_losses_for_logging(
                loss_calculator.loss_hist,
                loss_calculator.losses_unweighted_hist,
                loss_calculator.stddev_unweighted_hist,
            )

            if is_root():
                if stage == VAL:
                    logger.info(
                        f"""validation ({self.cf.general.run_id}) : {mini_epoch:03d} : 
                        {np.nanmean(avg_loss)}"""
                    )

                elif stage == TRAIN:
                    # samples per sec
                    dt = time.time() - self.t_start
                    len_dataset = len(self.data_loader) // self.batch_size_per_gpu
                    pstr = (
                        f"{mini_epoch:03d} : {bidx:05d}/{len_dataset:05d} : "
                        + f"{self.cf.general.istep:06d} : loss = {np.nanmean(avg_loss):.4E} "
                        + f"(lr={self.lr_scheduler.get_lr():.2E}, "
                    )
                    if self.log_grad_norms:
                        pstr += f"gradient norm={self.last_grad_norm:.3f}, "
                    pstr += f"s/sec={(print_freq * self.batch_size_per_gpu) / dt:.3f})"
                    logger.info(pstr)
                    logger.info("\t")

                for key, value in losses_all.items():
                    if key.endswith("avg"):
                        val = np.nan if np.isnan(value).all() else f"{np.nanmean(value):0.4E}"
                        logger.info(
                            f"{key} : {val} \t",
                        )
                logger.info("\n")

            self.t_start = time.time()

    def _log_collapse_metrics(self, stage: Stage) -> None:
        """
        Log cached collapse monitoring metrics.
        """
        metrics = self.collapse_monitor.get_cached_metrics()
        if metrics and is_root():
            metrics["num_samples"] = self.cf.general.istep
            self.train_logger.log_metrics(stage, metrics)
