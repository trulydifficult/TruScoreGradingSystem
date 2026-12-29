# TruScore Dataset Pipeline Contract

Status: Proposed operational specification  
Reference: `DATASET_PIPELINE_CAPABILITY_MAP.md` and the 524-card dual-contour workflow

## Contract rule

An advertised dataset/model pair is trainable only when every section below is
filled with source-backed behavior and the required evidence exists. The
dual-contour path demonstrates the expected shape of a contract; it is not to
be copied as an implementation shortcut.

## Per-pipeline contract template

Copy this template once per exact `dataset_type + pipeline` pair. Keep the
contract next to the implementation or in the relevant project-brain record;
do not create one generic contract that hides model-specific requirements.

```yaml
contract_version: 1
capability_id: <stable-kebab-case-id>
dataset_type: <exact-picker-key>
pipeline: <exact-pipeline-key>
publication_state: planned | source-verified | verified | unsupported | historical
owner_modules:
  authoring: <path>
  annotation: <path>
  conversion: <path>
  verification: <path>
  export: <path>
  queue: <path>
  trainer: <path>

source_data:
  image_modalities: [<rgb|depth|multi-light|...>]
  provenance_required: true
  identity_and_split_rule: <physical-card/group rule>
  forbidden_shortcuts: [<boxes-as-masks|synthetic-labels|...>]

annotation:
  schema_version: <version>
  label_types: [<bbox|polygon|mask|class|rating|normal|...>]
  required_labels: [<label definitions>]
  optional_labels: [<label definitions>]
  completion_rule: <all required labels and review state>

conversion:
  input_schema: <schema>
  output_schema: <trainer schema>
  deterministic: true
  mapping_rules: [<explicit mappings>]
  rejection_rules: [<invalid geometry, missing label, mismatch, ...>]

verification:
  rendered_overlay: <what the user sees>
  checks: [<geometry, class, image match, completeness, ...>]
  approval_state: <required persisted state>
  export_blocked_until_approved: true

export:
  format: <COCO|YOLO|custom|...>
  required_files: [<images, labels, config, manifest, ...>]
  metadata_fields: [<fields>]
  split_rule: <deterministic rule>
  atomic_publish: true
  source_untouched: true

queue:
  handoff_directory: <pending contract>
  discovery_rule: <how the job is found>
  configuration_schema: <trainer configuration contract>
  approval_rule: <exact settings and approval requirements>
  blocked_state: <visible state/event when not ready>
  restart_behavior: <save/reopen/reconcile behavior>

trainer:
  registry_key: <exact key>
  architecture: <exact architecture>
  backend: <actual backend>
  supported_settings: [<settings that genuinely affect execution>]
  rejected_settings: [<settings that fail explicitly>]
  metrics: [<task-appropriate metrics>]
  artifacts: [<best, final, logs, events, manifests, ...>]
  recovery_policy: <interrupt/resume behavior>

evidence:
  source_tests: [<commands>]
  queue_gui: pending | passed | not-run
  native_training: pending | passed | not-run
  evaluation: pending | passed | not-run
  limitations: [<unverified claims>]
```

## Acceptance gates

An agent may advance a pair only in this order:

1. **Authoring:** project creation persists the exact pair and source inputs.
2. **Labels:** required annotations and conversions are explicit and complete.
3. **Verification:** overlays show the actual converted targets; approval is
   persisted and export is blocked before approval.
4. **Export:** output is deterministic, complete, provenance-bound, and atomic.
5. **Queue:** save/reopen/withdraw/dispatch behavior preserves exact settings;
   blocked jobs remain visible and are not misreported as idle.
6. **Training:** the selected trainer consumes the exported representation and
   does not silently substitute architecture, device, optimizer, or labels.
7. **Evidence:** artifacts, logs, checkpoints, metrics, and limitations are
   recorded with exact commands and environment details.

Passing a headless test does not pass GUI, GPU, or accuracy gates. A failed gate
leaves the pair `planned` or `unsupported`; it must not be published as ready.

## Failure contract

Every invalid state must identify the failing gate, pair, source artifact, and
operator action required to continue. Silent fallback, fabricated labels,
invented metrics, and automatic destructive repair are prohibited.
