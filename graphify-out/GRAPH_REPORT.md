# Graph Report - mimo-score-channels  (2026-12-21)

## Corpus Check
- 128 files · ~69,999 words
- Verdict: corpus is large enough that graph structure adds value.
- Unclassified: 8 file(s) not represented in the graph (top: (none) 4, .ipynb 3, .lock 1)

## Summary
- 1005 nodes · 1843 edges · 84 communities (59 shown, 25 thin omitted)
- Extraction: 98% EXTRACTED · 2% INFERRED · 0% AMBIGUOUS · INFERRED: 39 edges (avg confidence: 0.86)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- IEEE Paper Suite & NCSNppLite
- Ncsn Runner Module
- Classical, GAN & Unrolled Baselines
- Ncsn Original Module
- CelebA Dataset & Utils
- Inception v3 FID Network
- IEEE Paper Suite & NCSNppLite
- IEEE Figure Generators
- NCSNv2 & RefineNet Layers
- NCSNv2 & RefineNet Layers
- FID Score Computation
- Bedroom Module
- CelebA Dataset & Utils
- Church Module
- Cifar10 Module
- Ffhq Module
- Tower Module
- NCSNv2 & RefineNet Layers
- Auxiliary Basic CNN Blocks
- Conditional Normalization Layers
- Bedroom Module
- Bedroom Module
- CelebA Dataset & Utils
- Church Module
- Church Module
- Cifar10 Module
- Ffhq Module
- Tower Module
- Tower Module
- Nearest Neighbor Evaluation
- NCSNv2 & RefineNet Layers
- Main Module
- CelebA Dataset & Utils
- Cifar10 Module
- Ffhq Module
- Ffhq Module
- Bedroom Module
- CelebA Dataset & Utils
- Church Module
- Cifar10 Module
- Ffhq Module
- Tower Module
- Auxiliary Basic CNN Blocks
- Bedroom Module
- CelebA Dataset & Utils
- Church Module
- Cifar10 Module
- Ffhq Module
- Tower Module
- Classical, GAN & Unrolled Baselines
- Bedroom Module
- CelebA Dataset & Utils
- Church Module
- Cifar10 Module
- Ffhq Module
- Tower Module
- Auxiliary Basic CNN Blocks
- Auxiliary Basic CNN Blocks
- Auxiliary Basic CNN Blocks
- Loaders Module
- Bedroom Module
- CelebA Dataset & Utils
- Church Module
- Cifar10 Module
- Ffhq Module
- Tower Module
- Inception v3 FID Network
- Inception v3 FID Network
- Inception v3 FID Network
- Auxiliary Basic CNN Blocks
- Auxiliary Basic CNN Blocks
- Auxiliary Basic CNN Blocks
- Ncsn Module
- Conditional Normalization Layers
- Conditional Normalization Layers
- Conditional Normalization Layers
- Conditional Normalization Layers
- Conditional Normalization Layers
- Conditional Normalization Layers
- Conditional Normalization Layers
- Auxiliary Basic CNN Blocks
- Auxiliary Basic CNN Blocks
- Auxiliary Basic CNN Blocks
- Pyproject Module

## God Nodes (most connected - your core abstractions)
1. `NCSNv2Deepest` - 50 edges
2. `EMAHelper` - 22 edges
3. `conv()` - 16 edges
4. `get_sigmas()` - 14 edges
5. `main()` - 14 edges
6. `sampling` - 13 edges
7. `sampling` - 13 edges
8. `sampling` - 13 edges
9. `sampling` - 13 edges
10. `sampling` - 13 edges

## Surprising Connections (you probably didn't know these)
- `main()` --calls--> `NCSNv2Deepest`  [EXTRACTED]
  notebooks/eval_beamspace_vs_spatial.py → ncsnv2/models/ncsnv2.py
- `main()` --calls--> `NCSNv2Deepest`  [EXTRACTED]
  notebooks/eval_warm_start_sdedit.py → ncsnv2/models/ncsnv2.py
- `run_evaluation()` --calls--> `NCSNv2Deepest`  [EXTRACTED]
  notebooks/quick_sampler_eval.py → ncsnv2/models/ncsnv2.py
- `main()` --calls--> `NCSNv2Deepest`  [EXTRACTED]
  notebooks/resume_train_beamspace.py → ncsnv2/models/ncsnv2.py
- `main()` --calls--> `NCSNv2Deepest`  [EXTRACTED]
  notebooks/test_beamspace_ddim_ode.py → ncsnv2/models/ncsnv2.py

## Import Cycles
- None detected.

## Communities (84 total, 25 thin omitted)

### Community 0 - "IEEE Paper Suite & NCSNppLite"
Cohesion: 0.05
Nodes (49): NCSNv2Deepest, main(), run_msbl_known_sigma(), run_msbl_mackay_sigma(), run_msbl_unknown_sigma(), main(), run_batched_beamspace_ald(), run_batched_spatial_ald() (+41 more)

### Community 1 - "Ncsn Runner Module"
Cohesion: 0.08
Nodes (25): data_transform(), get_dataset(), inverse_data_transform(), logit_transform(), get_fid(), get_fid_stats_path(), anneal_dsm_score_estimation(), get_optimizer() (+17 more)

### Community 2 - "Classical, GAN & Unrolled Baselines"
Cohesion: 0.06
Nodes (8): DnCNN, LDAMP, SRCNN, ConvBlock, FlippedNormUnet, NormUnet, TransposeConvBlock, Unet

### Community 3 - "Ncsn Original Module"
Cohesion: 0.04
Nodes (48): data, channels, dataset, gaussian_dequantization, image_size, logit_transform, num_workers, random_flip (+40 more)

### Community 4 - "CelebA Dataset & Utils"
Cohesion: 0.09
Nodes (11): CelebA, check_integrity(), download_file_from_google_drive(), download_url(), gen_bar_updater(), _get_confirm_token(), list_dir(), list_files() (+3 more)

### Community 5 - "Inception v3 FID Network"
Cohesion: 0.14
Nodes (4): fid_inception_v3(), FIDInceptionE_1, FIDInceptionE_2, _inception_v3()

### Community 6 - "IEEE Paper Suite & NCSNppLite"
Cohesion: 0.12
Nodes (6): _CondRCU, GaussianFourierProjection, NCSNppLite, res(), _RefineBlock, ResidualBlockContinuous

### Community 7 - "IEEE Figure Generators"
Cohesion: 0.28
Nodes (12): draw_arrow(), draw_box(), draw_polyline_arrow(), main(), main(), make_fig2_sparsity_and_training(), make_fig3_full_snr(), make_fig4_latency_tradeoff() (+4 more)

### Community 8 - "NCSNv2 & RefineNet Layers"
Cohesion: 0.21
Nodes (6): ConditionalResidualBlock, CondRefineBlock, get_act(), RefineBlock, ResidualBlock, get_normalization()

### Community 9 - "NCSNv2 & RefineNet Layers"
Cohesion: 0.16
Nodes (7): conv1x1(), ConvMeanPool, dilated_conv3x3(), MeanPoolConv, spectral_norm(), stride_conv3x3(), UpsampleConv

### Community 10 - "FID Score Computation"
Cohesion: 0.21
Nodes (7): calculate_activation_statistics(), calculate_fid_given_paths(), calculate_frechet_distance(), _compute_statistics_of_path(), get_activations(), imread(), tqdm()

### Community 11 - "Bedroom Module"
Cohesion: 0.15
Nodes (13): sampling, batch_size, ckpt_id, data_init, denoise, fid, final_only, inpainting (+5 more)

### Community 12 - "CelebA Dataset & Utils"
Cohesion: 0.15
Nodes (13): sampling, batch_size, ckpt_id, data_init, denoise, fid, final_only, inpainting (+5 more)

### Community 13 - "Church Module"
Cohesion: 0.15
Nodes (13): sampling, batch_size, ckpt_id, data_init, denoise, fid, final_only, inpainting (+5 more)

### Community 14 - "Cifar10 Module"
Cohesion: 0.15
Nodes (13): sampling, batch_size, ckpt_id, data_init, denoise, fid, final_only, inpainting (+5 more)

### Community 15 - "Ffhq Module"
Cohesion: 0.15
Nodes (13): sampling, batch_size, ckpt_id, data_init, denoise, fid, final_only, inpainting (+5 more)

### Community 16 - "Tower Module"
Cohesion: 0.15
Nodes (13): sampling, batch_size, ckpt_id, data_init, denoise, fid, final_only, inpainting (+5 more)

### Community 17 - "NCSNv2 & RefineNet Layers"
Cohesion: 0.18
Nodes (4): CondCRPBlock, CondMSFBlock, CondRCUBlock, conv3x3()

### Community 18 - "Auxiliary Basic CNN Blocks"
Cohesion: 0.35
Nodes (8): conv(), downsample_avgpool(), downsample_maxpool(), downsample_strideconv(), sequential(), upsample_convtranspose(), upsample_pixelshuffle(), upsample_upconv()

### Community 20 - "Bedroom Module"
Cohesion: 0.18
Nodes (11): data, category, channels, dataset, gaussian_dequantization, image_size, logit_transform, num_workers (+3 more)

### Community 21 - "Bedroom Module"
Cohesion: 0.18
Nodes (11): model, ema, ema_rate, ngf, nonlinearity, normalization, num_classes, sigma_begin (+3 more)

### Community 22 - "CelebA Dataset & Utils"
Cohesion: 0.18
Nodes (11): model, ema, ema_rate, ngf, nonlinearity, normalization, num_classes, sigma_begin (+3 more)

### Community 23 - "Church Module"
Cohesion: 0.18
Nodes (11): data, category, channels, dataset, gaussian_dequantization, image_size, logit_transform, num_workers (+3 more)

### Community 24 - "Church Module"
Cohesion: 0.18
Nodes (11): model, ema, ema_rate, ngf, nonlinearity, normalization, num_classes, sigma_begin (+3 more)

### Community 25 - "Cifar10 Module"
Cohesion: 0.18
Nodes (11): model, ema, ema_rate, ngf, nonlinearity, normalization, num_classes, sigma_begin (+3 more)

### Community 26 - "Ffhq Module"
Cohesion: 0.18
Nodes (11): model, ema, ema_rate, ngf, nonlinearity, normalization, num_classes, sigma_begin (+3 more)

### Community 27 - "Tower Module"
Cohesion: 0.18
Nodes (11): data, category, channels, dataset, gaussian_dequantization, image_size, logit_transform, num_workers (+3 more)

### Community 28 - "Tower Module"
Cohesion: 0.18
Nodes (11): model, ema, ema_rate, ngf, nonlinearity, normalization, num_classes, sigma_begin (+3 more)

### Community 29 - "Nearest Neighbor Evaluation"
Cohesion: 0.24
Nodes (5): _compute_features_of_path(), get_activations(), get_nearest_neighbors(), imread(), tqdm()

### Community 30 - "NCSNv2 & RefineNet Layers"
Cohesion: 0.18
Nodes (3): CRPBlock, MSFBlock, RCUBlock

### Community 31 - "Main Module"
Cohesion: 0.24
Nodes (3): dict2namespace(), main(), parse_args_and_config()

### Community 32 - "CelebA Dataset & Utils"
Cohesion: 0.20
Nodes (10): data, channels, dataset, gaussian_dequantization, image_size, logit_transform, num_workers, random_flip (+2 more)

### Community 33 - "Cifar10 Module"
Cohesion: 0.20
Nodes (10): data, channels, dataset, gaussian_dequantization, image_size, logit_transform, num_workers, random_flip (+2 more)

### Community 34 - "Ffhq Module"
Cohesion: 0.20
Nodes (10): data, channels, dataset, gaussian_dequantization, image_size, logit_transform, num_workers, random_flip (+2 more)

### Community 36 - "Bedroom Module"
Cohesion: 0.22
Nodes (9): fast_fid, batch_size, begin_ckpt, end_ckpt, ensemble, n_steps_each, num_samples, step_lr (+1 more)

### Community 37 - "CelebA Dataset & Utils"
Cohesion: 0.22
Nodes (9): fast_fid, batch_size, begin_ckpt, end_ckpt, ensemble, n_steps_each, num_samples, step_lr (+1 more)

### Community 38 - "Church Module"
Cohesion: 0.22
Nodes (9): fast_fid, batch_size, begin_ckpt, end_ckpt, ensemble, n_steps_each, num_samples, step_lr (+1 more)

### Community 39 - "Cifar10 Module"
Cohesion: 0.22
Nodes (9): fast_fid, batch_size, begin_ckpt, end_ckpt, ensemble, n_steps_each, num_samples, step_lr (+1 more)

### Community 40 - "Ffhq Module"
Cohesion: 0.22
Nodes (9): fast_fid, batch_size, begin_ckpt, end_ckpt, ensemble, n_steps_each, num_samples, step_lr (+1 more)

### Community 41 - "Tower Module"
Cohesion: 0.22
Nodes (9): fast_fid, batch_size, begin_ckpt, end_ckpt, ensemble, n_steps_each, num_samples, step_lr (+1 more)

### Community 42 - "Auxiliary Basic CNN Blocks"
Cohesion: 0.22
Nodes (3): CALayer, RCABlock, RCAGroup

### Community 43 - "Bedroom Module"
Cohesion: 0.25
Nodes (8): training, anneal_power, batch_size, log_all_sigmas, n_epochs, n_iters, snapshot_freq, snapshot_sampling

### Community 44 - "CelebA Dataset & Utils"
Cohesion: 0.25
Nodes (8): training, anneal_power, batch_size, log_all_sigmas, n_epochs, n_iters, snapshot_freq, snapshot_sampling

### Community 45 - "Church Module"
Cohesion: 0.25
Nodes (8): training, anneal_power, batch_size, log_all_sigmas, n_epochs, n_iters, snapshot_freq, snapshot_sampling

### Community 46 - "Cifar10 Module"
Cohesion: 0.25
Nodes (8): training, anneal_power, batch_size, log_all_sigmas, n_epochs, n_iters, snapshot_freq, snapshot_sampling

### Community 47 - "Ffhq Module"
Cohesion: 0.25
Nodes (8): training, anneal_power, batch_size, log_all_sigmas, n_epochs, n_iters, snapshot_freq, snapshot_sampling

### Community 48 - "Tower Module"
Cohesion: 0.25
Nodes (8): training, anneal_power, batch_size, log_all_sigmas, n_epochs, n_iters, snapshot_freq, snapshot_sampling

### Community 50 - "Bedroom Module"
Cohesion: 0.29
Nodes (7): optim, amsgrad, beta1, eps, lr, optimizer, weight_decay

### Community 51 - "CelebA Dataset & Utils"
Cohesion: 0.29
Nodes (7): optim, amsgrad, beta1, eps, lr, optimizer, weight_decay

### Community 52 - "Church Module"
Cohesion: 0.29
Nodes (7): optim, amsgrad, beta1, eps, lr, optimizer, weight_decay

### Community 53 - "Cifar10 Module"
Cohesion: 0.29
Nodes (7): optim, amsgrad, beta1, eps, lr, optimizer, weight_decay

### Community 54 - "Ffhq Module"
Cohesion: 0.29
Nodes (7): optim, amsgrad, beta1, eps, lr, optimizer, weight_decay

### Community 55 - "Tower Module"
Cohesion: 0.29
Nodes (7): optim, amsgrad, beta1, eps, lr, optimizer, weight_decay

### Community 60 - "Bedroom Module"
Cohesion: 0.40
Nodes (4): test, batch_size, begin_ckpt, end_ckpt

### Community 61 - "CelebA Dataset & Utils"
Cohesion: 0.40
Nodes (4): test, batch_size, begin_ckpt, end_ckpt

### Community 62 - "Church Module"
Cohesion: 0.40
Nodes (4): test, batch_size, begin_ckpt, end_ckpt

### Community 63 - "Cifar10 Module"
Cohesion: 0.40
Nodes (4): test, batch_size, begin_ckpt, end_ckpt

### Community 64 - "Ffhq Module"
Cohesion: 0.40
Nodes (4): test, batch_size, begin_ckpt, end_ckpt

### Community 65 - "Tower Module"
Cohesion: 0.40
Nodes (4): test, batch_size, begin_ckpt, end_ckpt

## Knowledge Gaps
- **1 isolated node(s):** `score-based-channels`
  These have ≤1 connection - possible missing edges. (Counts symbols only; 572 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **25 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `NCSNv2Deepest` connect `IEEE Paper Suite & NCSNppLite` to `NCSNv2 & RefineNet Layers`, `Ncsn Runner Module`?**
  _High betweenness centrality (0.014) - this node is a cross-community bridge._
- **What connects `score-based-channels` to the rest of the system?**
  _1 weakly-connected nodes found - possible missing edges._
- **Should `IEEE Paper Suite & NCSNppLite` be split into smaller, more focused modules?**
  _Cohesion score 0.051915708812260535 - nodes in this community are weakly interconnected._
- **Why does `PixelUnShuffle` connect `Auxiliary Basic CNN Blocks` to `Auxiliary Basic CNN Blocks`?**
  _High betweenness centrality (0.013) - this node is a cross-community bridge._
- **Should `Ncsn Runner Module` be split into smaller, more focused modules?**
  _Cohesion score 0.07987711213517665 - nodes in this community are weakly interconnected._
- **Why does `NCSN` connect `Ncsn Runner Module` to `NCSNv2 & RefineNet Layers`, `Conditional Normalization Layers`?**
  _High betweenness centrality (0.013) - this node is a cross-community bridge._
- **Should `Classical, GAN & Unrolled Baselines` be split into smaller, more focused modules?**
  _Cohesion score 0.05669199298655757 - nodes in this community are weakly interconnected._