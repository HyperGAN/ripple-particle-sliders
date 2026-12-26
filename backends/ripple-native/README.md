# Ripple native owner API

This opt-in subproject exposes the captured `ripple_native` backend for the full original Ripple-65B Preview NVFP4 revision. The root `ripple_particle_sliders` package owns the bounded software fixtures. Use a separate environment: this profile requires Transformers 4.57.6, whereas the historical root package pins a different stack.

Fresh native jobs use the `particle-joint2-r16-v1` recipe, the current leaderboard winner, on all 320 Q/K/V/O projections across 80 blocks. Each projection gets a shared-net rank-16 branch (alpha 8, zero-initialized up) with its own router into one shared 256 × 4 particle cloud, and all branches share one width-384 mixing net. For each matched last-token response, the width-128, spectrally normalized joint2 critic reads the [candidate, target, neutral] triplet and scores `0.5 * (J(c, t, n) - J(t, c, n))`, so the teacher itself scores exactly zero. Set `source_profile="anima-2b-v2"` for the previous cycle28 recipe (branch width 96, paired-form critic). The stock ParticleGAN 0.18.1 game on core 0.18.1 (`0fcc428a`) uses Unified v20, common noise σ = 0.15, response scale 1 and RAW weights. The original 5120-wide response, chunk256 and W4A4 activation identity-STE/BF16 reference GEMM still define the native host.

A reduced CPU software fixture exercises all 320 target attachments, trains for two updates and replays RAW exactly. The fixture uses random FP32 decoder weights and a synthetic 5120-wide readout. Full pretrained NVFP4 training still requires the original authenticated tensor and tokenizer cache. The prior 128 × 4 cohorts and packets have [their original source and dependency pins](https://github.com/HyperGAN/ripple-particle-sliders/tree/75d9397ee507a63534225f3ec365cd225891c899).

## Install the separate profile

From this repository checkout, in an isolated compatible environment:

```sh
python -m pip install ./backends/ripple-native
```

This subproject pins ParticleGAN 0.18.1, Transformers 4.57.6 and the shared
core commit. It checks the core source bytes and uses Unified v20 with weight
EMA disabled. PyTorch >=2.13,<3 is required. Open source-bound FULL and RAW
files with the revision and pins that produced them.
[ParticleGAN 0.16.2 paired runtime](https://github.com/HyperGAN/ripple-particle-sliders/tree/a92cfbf9202b056f461a79df735e628f7f5bfcbd/backends/ripple-native)

## Supply authenticated offline inputs and a real owner

The caller supplies the complete original model tensor-cache directory and its exact `manifest.json` SHA256, authenticated tokenizer assets, the original matched token-row JSON, and an already completed matching teacher cache. Token rows are a JSON list of objects with exactly `neutral_ids` and `positive_ids`; each is a distinct, complete in-vocabulary sequence of 1–128 tokens. The teacher cache has schema `Ripple-engine-original-native-teachers-v1`, native Source/numerical identity and one full FP32 `(1,5120)` neutral/target pair per row. Do not reconstruct or relabel teacher results from an incomplete attempt.

The original ordinary factory can collect teachers on a *fresh* construction if its teacher file is absent. The examples below require the completed file before opening. Strict FULL restore refuses a missing or changed cache. No teacher collector is invoked by these instructions.

CUDA requires a runner-owned `OwnedCUDAAdmission`. The runner acquires and retains two real physical shared leases plus one role-exclusive lease, authenticates its own receipt, maps the logical device to the actual physical UUID, and supplies a live checker covering its caps, floors, lock modes and lifetime. The backend checks held FD/path identities and the actual CUDA UUID; it does not create resource admission. Keep the admission context and every lease alive through construction, work and close. Receipt field names describe evidence, not permission to invent it.

```python
from ripple_native.ownership import HeldLease, OwnedCUDAAdmission

# Every value below comes from your runner's genuine admitted lifetime.
owner = OwnedCUDAAdmission(
    device=logical_device, physical_uuid=physical_uuid,
    owner_receipt=actual_owner_receipt,  # {path, bytes, sha256}
    physical_shared=(HeldLease(physical_lease_path_0, held_shared_fd_0),
                     HeldLease(physical_lease_path_1, held_shared_fd_1)),
    role_exclusive=HeldLease(role_lease_path, held_exclusive_fd),
    check_live=check_actual_owned_lifetime,
)
```

These are owner inputs supplied by your application, not literal grant files or a standalone launcher provided by this package. No automatic GPU choice, resource claim or foreign-job change occurs.

## Fresh training and exact FULL restore

Resolve fresh versus restore before opening. Keep the exact configuration, paths, original Source and cohort for a FULL restore. Fresh initialization uses the official scoped ParticleGAN initializer before optimizers, preserving original Parameter objects, declared host scales, zero-UP weights and the original unit-standard-deviation R2Normal bank. Restore validates the original receipt and skips fresh initialization. EMA is explicitly disabled for adapter, critic and bank weights; scalar optimizer statistics remain unchanged.

```python
from pathlib import Path
from ripple_native import factory
from ripple_native.ownership import admitted
from ripple_native_public.delivery import TRAINING
from particle_sliders.execution.session_worker import export_policy, save_checkpoint, deliver

teacher_path = Path(completed_teacher_cache).absolute()
if not teacher_path.is_file():
    raise ValueError("an authentic completed teacher cache is required")

cfg = factory.config(
    cohort_id,
    cache_dir=str(Path(original_model_cache).absolute()),
    cache_manifest_sha256=authenticated_manifest_sha256,
    training_file=str(Path(matched_token_rows).absolute()),
    teacher_cache=str(teacher_path), device=owner.device,
    steps=128, batch=2, seed=7, ema_decay=None,
    lr=.012, d_lr_mult=1.5, prior_lr_mult=2.5,
)

# resume_FULL is None for a new fit, otherwise the previous training.pt path.
output = Path(new_candidate_directory)
output.mkdir(parents=True, exist_ok=False)
policy = export_policy(None, resume_FULL)
with admitted(owner):
    with TRAINING.open_training(cfg, resume=resume_FULL) as session:
        session.train(stop_after=stop_after)  # e.g. 32 within the fixed horizon128
        checkpoint = save_checkpoint(session, output / "training.pt", policy, marker=output / "checkpoint.json")
        RAW = deliver(session, output, checkpoint, selection="raw", export_format="v2",
                      extra_files=("training.pt", "checkpoint.json"))
```

Fresh delivery fits the paired up projections on training rows and writes the native-only `adapter-v2.pt`, its `.export-v2.json` receipt and a manifest. An identity decision retains the original projections. Use the delivered file for generation and strength comparisons. The whole-game `training.pt` contains the unmodified optimizer and generator state. Resume with the same configuration and its adjacent `checkpoint.json`. Older unmarked FULLs retain their original raw delivery behavior. The completed one-garden RAW32 comparison remains in [LEARNING-RATES.md](LEARNING-RATES.md).

## RAW finished-text inference

Use the additive public text facade. The captured core's generic `.render()` passes an `images=None` keyword that the unchanged Ripple text callbacks do not accept. The facade follows the existing successful text call sequence while retaining the original backend/factory identity, core observation/RNG restoration and retryable cleanup. It lives in the sibling `ripple_native_public` namespace so it cannot change the original backend's recursive Source identity.

Pass `step_gains` to the public text session to vary RAW adapter strength over
output positions. Provide one nonnegative multiplier per planned
`max_new_tokens`. The first gain applies to the forward that predicts the first
output token. Each resolved strength must be in `[0, 1]`. Native EOS can stop
the trajectory early. The result records both requested and applied strengths.

```python
output = session.render(ids=prompt_ids, max_new_tokens=4, strength=0.5,
                        step_gains=[1.5, 1.5, 0.5, 0.5], seed=7)
```

Compare scheduled and constant renders on matched native text before selecting a
profile. [Shared qualification guide](https://github.com/HyperGAN/particle-sliders/blob/main/docs/strength-schedules.md)

```python
from ripple_native_public.text_api import open_text_inference

request = dict(ids=complete_prompt_token_ids, max_new_tokens=64)
with admitted(owner):
    with open_text_inference(
        RAW,
        options=dict(cache_dir=cfg.options["cache_dir"],
                     cache_manifest_sha256=cfg.options["cache_manifest_sha256"],
                     device=owner.device),
        strength=1., native_request=request,
    ) as inference:
        output = inference.render(strength=1., seed=7, **request)
        output.save(new_text_path)  # also writes the native JSON sidecar
```

The complete prompt plus generation budget must fit 128 tokens, without truncation. Native generation uses the complete original vocabulary head and greedy argmax, including literal EOS; strengths are 0–1. Non-`None` image references, including an empty list, are refused before allocation/work. The facade neither retags RAW nor blends an older adapter. Keep its context manager so failures invoke original session cleanup; a failed close remains retryable and blocks further work until cleanup succeeds.

## Optional activation-dependent strength

Keep the original Ripple core installation for strict RAW provenance. Build a
separate wheel for the shared steering code and leave it uninstalled.

```sh
python -m pip wheel --no-deps --wheel-dir /path/to/steering-wheels \
  'particle-sliders-core @ git+https://github.com/HyperGAN/particle-sliders.git@b1f780decc516808cfd3019d5e5b674457161f86#subdirectory=packages/particle-sliders-core'
```

The facade verifies the exact CFP, CLABS and PSR module bytes in that wheel.
The original backend, package pin, admission, and artifact readers stay in
the captured runtime. Supply a measured policy to `.render()`:

```python
from ripple_native_public.adaptive_text import PrefixGate
from ripple_native_public.steering_core import load_steering_core

shared = load_steering_core(exact_269_wheel)
gate = PrefixGate(
    core=shared, layer=chosen_layer, method="cfp", parameter=calibrated_threshold,
    direction=calibrated_ripple_direction, intervention="residual",
    evidence_ref=calibration_receipt,
)
output = inference.render(ids=prompt_ids, max_new_tokens=token_budget,
                          strength=calibrated_strength, seed=generation_seed,
                          steering=gate)
```

- A residual gate (`intervention="residual"`) applies the paper's additive
  direction at the selected decoder input. CLABS uses its calibrated bias,
  explicit gate seed and shared `CLABSParameters`. The matched random gate
  takes a declared target rate and seed.
- A RAW gate (`intervention="raw_adapter"`, `layer=0`) measures the decoder
  input before the attention adapter and masks the native HNDL deltas by
  position. It keeps the saved RAW adapter and its original four projections
  per layer as the intervention. Layer 0 reads the latest token embedding.
  Later-layer contextual signals are available to residual gates.
- `PrefixPromptSteering(core=shared, layer=chosen_layer, fitted=fitted_psr,
  evidence_ref=fit_receipt)` uses fitted FP32 S-PSR from aligned native
  activation pairs. Load the fitted coefficients into the shared
  `shared.prompt.PromptSteering` with Ripple's full hidden width.

Ripple refreshes the entire prefix for every native greedy prediction. The last
prompt token is the first decision position, and earlier prompt positions
receive no edit. Each refresh reapplies previous decisions, or fitted PSR
coefficients, at their original positions. It reads the latest residual before
editing and advances the gate only once. Native EOS ends the decision sequence.
The sidecar records the chosen layer, evidence reference, every position and
effective strength, and realized on/off counts. A RAW gate whose eligible
positions all fire still leaves earlier prompt positions at base strength; a
scalar native render applies its strength to the entire prefix. Keep
`step_gains` for that original per-forward control. It is mutually exclusive
with `steering`.

Fit the Ripple-compatible SAE direction and tune the threshold or bias on
disjoint, active native calibration rollouts following the shared guide.
Keep the checkpoint, prompts, decode profile and measured intervention budget
matched when comparing finished-output gain with OFF and fixed or random
controls. Score the intended effect separately from the qualified catastrophic
output check. Existing garden measurements are fixed-strength examples. The
pretrained adaptive effect requires a fitted Ripple residual artifact and
held-out finished text. [Shared equations and calibration](https://github.com/HyperGAN/particle-sliders/blob/b1f780decc516808cfd3019d5e5b674457161f86/docs/strength-schedules.md#activation-dependent-steering)

The CPU qualification uses a tiny implementation of Ripple's packed
streaming model, local and global attention, HNDL adapter branches, and the
native greedy vocabulary head. It covers replay, EOS, exact OFF and constant
controls where the evaluated positions match, and failure cleanup.

```sh
RIPPLE_TEST_STEERING_WHEEL=/path/to/exact-269.whl python -m pytest \
  -c /dev/null /absolute/checkout/backends/ripple-native/tests/test_adaptive_text.py
```

## Saved campaign factory identities

The [saved cached-only profile assets](https://github.com/HyperGAN/ripple-particle-sliders/blob/88c0ff8c640169d25866636842775ad43e4ce41b/backends/ripple-native/profiles/saved-full80-cached-only-v1/README.md) preserve the exact `cache_factory.py` `c7c5141a…` and `durable_teachers.py` `b3401177…` used by the captured execution composition. They are source assets, not replacement default backends. A FULL manifest made by that factory is not interchangeable with the ordinary factory above. RAW continues to use the original inference factory identity. No saved manifest, Source digest, receipt or checkpoint should be rewritten to make a different factory appear compatible.

## New facade software cases

All four new synthetic CPU cases in `tests/scoped_text_owner_check.py` passed on 2026-11-11 against the genuine installed wheel, from a neutral directory with exact Source/RECORD checks and no source `PYTHONPATH`. See the [software validation record](validation/installed-owner-api-20261111.json). They cover forwarding/`None` filtering and original owner identity, pre-work reference refusal, actual core observation restoration/close after callback failure, and retry after a failed close. They do not load Ripple weights, collect teachers or perform optimizer updates. The opt-in filename stays outside default pytest discovery.

With the compatible dependencies and the genuine wheel installed, a future owner may explicitly invoke the fixture from a neutral directory, without a source `PYTHONPATH`:

```sh
python -m pytest -c /dev/null /absolute/checkout/backends/ripple-native/tests/scoped_text_owner_check.py
```

The offline wheel build and installation completed; the installed helper checks above passed. Full pretrained/native execution through this public wheel remains unverified. The saved campaign runs retain their original execution owners and dependency composition.

## Saved finished-output comparison · 32 updates

This is a completed finite comparison in the captured profile. One matched garden native text case, original full80-layer/width5120/rank8/h128/b2/seed7 profile. The old OFF first be32c89f intensity0 and G012 first5fdcb603 intensity3/gain3 are reused literally; only the genuinely missing G001 ON first is new. Frozen Qwen3VL text-only ordinal0..4 intensity difference, not probability, calibrated semantic accuracy or broader prompt-bank completion. Original bank0.03 remains active; all saved initial tensors/cache/RNG and interrupted UNKNOWN attempts remain retained.

| Arm | G | Actual D | Actual bank | ON minus matched OFF |
| --- | --- | --- | --- | --- |
| G012 | 0.012 | 0.018000000000000002 | 0.03 | 3 |
| G001 | 0.001 | 0.018000000000000002 | 0.03 | 2 |

Numerical best-tested set: **G012**. This identifies the higher measured scalar in this finite comparison. It does not establish a global optimum, useful effect, calibrated accuracy, categorical health or a product default.

Use the existing [native HOW](https://github.com/HyperGAN/ripple-particle-sliders/blob/main/backends/ripple-native/README.md) with the same model/source, cache/conditioning, native geometry, precision, rank8, batch2, horizon128 and seed7. Reuse the saved RAW32 artifacts; RAW is inference-only. An exact FULL resumes optimizer groups/scalar statistics, bank when present, streams and RNG. Fresh scoped initialization runs once before fresh optimizers; FULL/RAW loading does not initialize again.

Exact optimizer-option tuples for comparable future use:

- G012: `{"lr":0.012,"d_lr_mult":1.5,"ema_decay":null,"prior_lr_mult":2.5}`.
- G001: `{"lr":0.001,"d_lr_mult":18.0,"ema_decay":null,"prior_lr_mult":30.0}`.

Both arms used 32 actual updates within the unchanged h128 schedule; `ema_decay:null` and RAW/no EMA are retained. one garden case/raw0..4 text diagnostic; oldOFF0/G012ON3 reused. Automatic override/default fields remain null. No repeated search, first, extra confirmation or new qualification campaign is required to record this scoped comparison.

Evidence: Root adoption SHA256 `093d2e6eb557d7ebb594c257c42e03af429d29f2dd849152479faaf26dea02b5`; measurement SHA256 `9b8a2a5884dd8ae337cb47310c81895ea0d9f2c65a0e3ce79329e7e2070d2e73`. All older outcomes, ties, firsts and interrupted UNKNOWN attempts stay unchanged.

## Merge Ripple native adapters

Install this package with `pip install ".[merge]"`. Create one safetensors file containing the independently routed sources and their signed strengths.

```sh
particle-slider-merge --model ripple-llm --slider first.pt 0.75 --slider second.pt -0.4 --out merged.safetensors
```

Pass the result to `ripple_native_public.text_api.open_text_inference` with the same local options as a single source. Fixed token gains and adaptive steering control the whole rack. Historical RAW files require their original installed backend and base. Outer strength zero bypasses the merged effect. This exact representation retains the native parameter banks and uses approximately their combined storage.
