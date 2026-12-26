from __future__ import annotations

import json

from repository_intelligence.analysis.user_features import FeatureEvidence
from ui.features import _feature_summaries


def test_feature_summaries_are_matched_by_id_not_position() -> None:
    features = (
        FeatureEvidence(
            feature_id="feature-a",
            title_hint="Feature A",
            description_evidence=("A source-backed summary.",),
        ),
        FeatureEvidence(
            feature_id="feature-b",
            title_hint="Feature B",
            description_evidence=("Another source-backed summary.",),
        ),
    )
    response = json.dumps(
        [
            {
                "feature_id": "feature-b",
                "summary": "Another source-backed summary.",
            },
            {"feature_id": "feature-a", "summary": "A source-backed summary."},
        ]
    )

    assert _feature_summaries(response, features) == {
        "feature-a": "A source-backed summary.",
        "feature-b": "Another source-backed summary.",
    }
