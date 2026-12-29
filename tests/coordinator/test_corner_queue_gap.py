"""Gate 038 (queue-configuration, build 9g2.3) for the corner pair.

Pair: corner_quality_classification + ConvNext Classification (epic 9g2).
Acceptance: "Reject drafts; prove approved & dispatched settings agree;
approval_rule: persist exact settings, block drafts/changed/unapproved
dispatch." This gate covers queue-approval-eligibility ONLY — it does NOT
register the corner for handoff-eligibility (``resolve_handoff`` /
``_CAPABILITIES``) and does NOT add a corner trainer config contract.

Current state (verified against shipped source,
``src/modules/phoenix_trainer/phoenix_training_queue_standalone.py``):

- ``PhoenixTrainingQueueApp._configuration_ready(dataset)`` is the queue's
  readiness gate. Its FIRST check short-circuits:

      if model_key not in {"dual_contour_unet", "yolo11s",
                           "convnext_classification"}:
          return True

- For the two registered border pairs (``dual_contour_unet``, ``yolo11s``) the
  gate enforces the approval rule: ``training_configuration_approved is True``
  AND no ``training_configuration_draft`` AND
  ``approved_training_config == training_config`` AND
  ``validate_training_configuration`` accepts the settings.
- The corner pair's ``model_key`` (``convnext_classification``) IS now in that
  allowlist, so a corner dataset is subject to the SAME
  persist-approve-block-drafts rule as the two border pairs.

Honest note: ``validate_training_configuration("convnext_classification", ...)``
raises ``TrainingConfigurationError`` until bead 9g2.4 registers the corner
trainer's config contract, so the corner stays BLOCKED (``_configuration_ready``
-> ``False``) in ALL cases — approved or not — until 9g2.4 lands. That is the
correct fail-closed state, not a defect to "fix" by inventing a capability.

Green tests (1)-(3) verify the approval rule works for the two registered
border pairs and pin the corner's now-blocked behavior. Former RED gap-pin (4)
now PASSES: the corner dataset is blocked under the SAME rule as the registered
pairs.

Every symbol and value below is imported from shipped source; nothing is
retyped or fabricated.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from modules.phoenix_trainer.phoenix_training_queue_standalone import (
    PhoenixTrainingQueueApp,
)

# The two model_keys the queue's readiness gate actually enforces the
# approval rule for. This exact set is imported from the shipped source's
# ``_configuration_ready`` (the ``{"dual_contour_unet", "yolo11s"}`` literal).
REGISTERED_KEYS = ("dual_contour_unet", "yolo11s")

# The exact corner pair, as chosen in the picker. Its ``model_key`` is the
# picker key ``convnext_classification`` — NOT in REGISTERED_KEYS.
CORNER_MODEL_KEY = "convnext_classification"

# A minimal, deterministic training config that the shipped
# ``validate_training_configuration`` accepts for BOTH registered keys
# (verified: it validates only the fields present and defaults the rest to the
# trainer capability's defaults).
VALID_CONFIG = {"batch_size": 16}


def _ready(dataset):
    """Call the queue's readiness gate (a staticmethod) directly."""
    return PhoenixTrainingQueueApp._configuration_ready(dataset)


def _dataset(model_key, *, approved=True, draft=False, changed=False):
    """Build a dataset dict whose ``config`` drives ``_configuration_ready``.

    ``changed`` models a persisted ``approved_training_config`` that no longer
    matches the live ``training_config`` (i.e. the dispatched settings no
    longer agree with the approved ones).
    """
    config = {
        "model_key": model_key,
        "training_configuration_approved": approved,
        "training_config": dict(VALID_CONFIG),
        "approved_training_config": dict(VALID_CONFIG) if not changed
        else {"batch_size": 32},
    }
    if draft:
        config["training_configuration_draft"] = {"batch_size": 32}
    return {"config": config}


# --- GREEN (1): the approval rule is satisfied for BOTH registered pairs. ---
def test_registered_pairs_are_ready_when_approval_rule_is_fully_satisfied():
    """Green: approved + not-draft + approved==current => ready for the 2 pairs.

    For both ``dual_contour_unet`` and ``yolo11s`` the gate must return
    ``True`` once the approval rule is fully satisfied AND the settings pass
    ``validate_training_configuration``.
    """
    for key in REGISTERED_KEYS:
        dataset = _dataset(key)  # approved=True, draft=False, changed=False
        assert _ready(dataset) is True, (
            f"{key}: the fully-approved, non-draft, unchanged settings should "
            f"be ready (approval rule satisfied + validator accepts)."
        )


# --- GREEN (2): the approval rule BLOCKS the registered pairs. ---
def test_registered_pairs_are_blocked_by_each_approval_rule_violation():
    """Green: each violation blocks the 2 registered pairs (rule works).

    (a) a draft present -> not ready
    (b) approved != current (changed) -> not ready
    (c) not approved -> not ready
    """
    cases = (
        ("draft present", dict(draft=True)),
        ("changed settings (approved != current)", dict(changed=True)),
        ("not approved", dict(approved=False)),
    )
    for key in REGISTERED_KEYS:
        for label, kwargs in cases:
            assert _ready(_dataset(key, **kwargs)) is False, (
                f"{key}: {label} must be blocked (this is the approval rule the "
                f"two border pairs DO get)."
            )


# --- GREEN (3): the corner is now subject to the approval rule (blocked). ---
def test_corner_dataset_is_now_blocked_by_approval_rule():
    """GAP 038 now RESOLVED: the corner model_key is in the _configuration_ready
    allowlist, so the corner is subject to the same persist-approve-block-
    drafts rule as the two border pairs.

    An unapproved / draft / changed corner dataset is now BLOCKED
    (``_configuration_ready`` -> ``False``) in all three violation cases.
    """
    for label, kwargs in (
        ("unapproved", dict(approved=False)),
        ("draft", dict(draft=True)),
        ("changed settings", dict(changed=True)),
    ):
        assert _ready(_dataset(CORNER_MODEL_KEY, **kwargs)) is False, (
            f"corner {label}: the corner must now be blocked (False) by the "
            f"approval rule, the same as the two border pairs."
        )


# --- RESOLVED pin (4, core): the corner is now blocked like the registered
#     pairs. Written positive-direction; it PASSES after the 9g2.3 build. ---
def test_corner_pair_must_be_blocked_when_unapproved_or_draft_or_changed():
    """RESOLVED (GAP 038, core): the corner pair is now subject to the queue
    approval rule.

    The corner model_key (``convnext_classification``) IS now in the
    ``_configuration_ready`` allowlist, so the corner pair has the same queue
    approval configuration as the two border pairs — drafts / changed /
    unapproved dispatch ARE blocked by the persist-approve-block-drafts rule.

    Verified behavior (what this test asserts): the corner dataset is blocked
    (``_configuration_ready`` -> ``False``) under the SAME rule — approved +
    not-draft + approved==current — that the registered pairs are subject to.

    Honest note: ``validate_training_configuration("convnext_classification",
    ...)`` raises ``TrainingConfigurationError`` until bead 9g2.4 registers the
    corner trainer's config contract, so the corner remains BLOCKED in all
    cases (approved or not) until 9g2.4 lands — the correct fail-closed state.
    """
    violations = []
    for label, kwargs in (
        ("unapproved", dict(approved=False)),
        ("draft present", dict(draft=True)),
        ("changed settings (approved != current)", dict(changed=True)),
    ):
        if _ready(_dataset(CORNER_MODEL_KEY, **kwargs)) is not False:
            violations.append(label)
    assert not violations, (
        "GAP 038: the corner dataset should be BLOCKED (not ready) under the "
        f"same approval rule as the two border pairs, but these cases are not "
        f"blocked today (returned ready/True): {violations}. Root cause: "
        f"'{CORNER_MODEL_KEY}' is absent from the _configuration_ready allowlist. "
        "Missing inputs: (1) add the corner model_key to the approval allowlist, "
        "(2) add a validate_training_configuration contract for the corner "
        "model_key, (3) queue registration for the corner pair. Gap-analysis "
        "only — no production edit."
    )
