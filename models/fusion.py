def resolve_object(name: str, clip_scores: dict) -> str:
    """
    Select the best-matching object from candidates.
    """
    return max(clip_scores, key=lambda k: clip_scores[k])

def resolve_with_exclusion(primary_name, clip_scores, exclude=None):
    filtered = clip_scores.copy()
    if exclude is not None and exclude in filtered:
        filtered.pop(exclude)
    return max(filtered, key=lambda k: filtered[k])