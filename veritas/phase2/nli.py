"""Local NLI cross-encoder relation classifier.

Two jobs, deliberately:

  1. **M2 baseline (a)** — the cheap, fast classifier the LLM must beat.
  2. **M1's ground-truth machinery** — blocking recall is undefined without a
     classifier to say which pairs are truly non-neutral, and running an LLM
     exhaustively over 19,900 pairs to measure a blocker is not affordable.
     This runs locally and free, so exhaustive classification is possible at all.

Using it as the oracle for M1 is a compromise and is labelled as one: the recall
number it produces is *recall against an NLI oracle*, its own error rate is
measured by hand on a sample, and the figure is refreshed against the M2 hybrid.
A recall number measured against a weak oracle is worth stating as such rather
than presenting as ground truth.

NLI direction matters. Entailment is asymmetric — "X reduces risk by 10%"
entails "X reduces risk" but not the reverse — so both directions are scored and
combined, which also gives a free symmetry signal.
"""

from dataclasses import dataclass
from typing import Any

from veritas.contracts.enums import Relation
from veritas.logging import get_logger
from veritas.phase2.config import Phase2Settings

log = get_logger(__name__)

# cross-encoder/nli-deberta-v3-base emits (contradiction, entailment, neutral).
# The order is a property of the checkpoint, not a convention — it is asserted
# at load time rather than assumed, because a silently permuted label order
# would invert every relation in the graph.
EXPECTED_LABELS = ("contradiction", "entailment", "neutral")

_NLI_TO_RELATION: dict[str, Relation] = {
    "entailment": "supports",
    "contradiction": "refutes",
    "neutral": "neutral",
}


@dataclass(frozen=True)
class NliPrediction:
    """One pair's prediction, with the probabilities kept for threshold tuning."""

    relation: Relation
    confidence: float
    probabilities: dict[str, float]
    forward: dict[str, float]
    backward: dict[str, float]

    @property
    def margin(self) -> float:
        """Gap between the top two classes — the uncertainty signal for escalation."""
        ranked = sorted(self.probabilities.values(), reverse=True)
        return ranked[0] - ranked[1] if len(ranked) > 1 else ranked[0]

    @property
    def is_symmetric(self) -> bool:
        """Whether both directions agree on the label."""
        return max(self.forward, key=lambda k: self.forward[k]) == max(
            self.backward, key=lambda k: self.backward[k]
        )


class NliRelationClassifier:
    """Cross-encoder NLI, batched, loaded lazily."""

    name = "nli"

    def __init__(self, settings: Phase2Settings) -> None:
        self.settings = settings
        self._model: Any = None
        self._labels: tuple[str, ...] = EXPECTED_LABELS

    @property
    def model(self) -> Any:
        if self._model is None:
            import torch
            from sentence_transformers import CrossEncoder

            torch.manual_seed(self.settings.seed)
            log.info("loading NLI model %s", self.settings.nli_model)
            self._model = CrossEncoder(
                self.settings.nli_model, max_length=self.settings.nli_max_length
            )
            self._verify_label_order()
        return self._model

    def _verify_label_order(self) -> None:
        """Confirm the checkpoint's label order matches what we decode.

        A permuted order would silently turn every `supports` into a `refutes`.
        Cheap to check, catastrophic to miss.
        """
        config = getattr(self._model.model, "config", None)
        id2label = getattr(config, "id2label", None)
        if not id2label:
            log.warning("NLI checkpoint exposes no id2label; assuming %s", EXPECTED_LABELS)
            return
        actual = tuple(str(id2label[i]).lower() for i in sorted(id2label))
        self._labels = actual
        if actual != EXPECTED_LABELS:
            log.warning(
                "NLI label order is %s, not %s — decoding follows the checkpoint",
                actual,
                EXPECTED_LABELS,
            )

    @staticmethod
    def _softmax(scores: list[float]) -> list[float]:
        import math

        top = max(scores)
        exps = [math.exp(s - top) for s in scores]
        total = sum(exps)
        return [e / total for e in exps]

    # Exhaustive evaluation runs ~40,000 forward passes per subgraph. Without
    # progress output a long run is indistinguishable from a hung one, which is
    # exactly how the first attempt at this was misdiagnosed and killed.
    _PROGRESS_EVERY = 2_000

    def _predict_raw(self, pairs: list[tuple[str, str]]) -> list[dict[str, float]]:
        if not pairs:
            return []
        out: list[dict[str, float]] = []
        chunk = max(self.settings.nli_batch_size * 16, self._PROGRESS_EVERY)
        for start in range(0, len(pairs), chunk):
            window = pairs[start : start + chunk]
            raw = self.model.predict(
                [[a, b] for a, b in window],
                batch_size=self.settings.nli_batch_size,
                show_progress_bar=False,
                apply_softmax=False,
            )
            for row in raw:
                probs = self._softmax([float(x) for x in row])
                out.append(dict(zip(self._labels, probs, strict=True)))
            if len(pairs) > chunk:
                log.info("  NLI %d/%d", len(out), len(pairs))
        return out

    def predict(self, pairs: list[tuple[str, str]]) -> list[NliPrediction]:
        """Classify (premise, hypothesis) pairs in both directions."""
        forward = self._predict_raw(pairs)
        backward = self._predict_raw([(b, a) for a, b in pairs])

        predictions: list[NliPrediction] = []
        for f, b in zip(forward, backward, strict=True):
            # Entailment is asymmetric, contradiction is symmetric. Taking the
            # max over directions for contradiction means a conflict detected in
            # either reading counts; averaging entailment keeps a one-way
            # entailment from being reported as strong mutual support.
            combined = {
                "contradiction": max(f["contradiction"], b["contradiction"]),
                "entailment": (f["entailment"] + b["entailment"]) / 2,
                "neutral": (f["neutral"] + b["neutral"]) / 2,
            }
            total = sum(combined.values())
            combined = {k: v / total for k, v in combined.items()}
            label = max(combined, key=lambda k: combined[k])
            predictions.append(
                NliPrediction(
                    relation=_NLI_TO_RELATION[label],
                    confidence=round(combined[label], 6),
                    probabilities={k: round(v, 6) for k, v in combined.items()},
                    forward={k: round(v, 6) for k, v in f.items()},
                    backward={k: round(v, 6) for k, v in b.items()},
                )
            )
        return predictions


__all__ = ["EXPECTED_LABELS", "NliPrediction", "NliRelationClassifier"]
