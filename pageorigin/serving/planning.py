"""Choose one exact page origin and partition staged rows at each publication.

A byte page represents exactly the 256 scores ``origin .. origin + 255``.
Every already visible row must remain exactly representable, and an attached
reader pins the origin to the descriptor its issued byte was decoded against.
Among feasible origins the planner adopts as many staged rows as possible;
rows that cannot be represented exactly remain staged for a later publication.
"""
from bisect import bisect_left, bisect_right
from dataclasses import dataclass

from pageorigin.contracts import CODE_MAX


@dataclass(frozen=True, slots=True)
class PublicationPlan:
    origin: int
    visible: tuple[tuple[str, int], ...]
    adopted: tuple[tuple[str, int], ...]
    held: tuple[str, ...]


def _feasible(origin, low, high):
    if low is None:
        return True
    return origin <= low and origin + CODE_MAX >= high


def _count_fit(origin, ordered):
    return bisect_right(ordered, origin + CODE_MAX) - bisect_left(ordered, origin)


def _choose_origin(staged, visible_low, visible_high, current_origin, locked):
    if locked is not None:
        if not _feasible(locked, visible_low, visible_high):
            raise ValueError('reader lock cannot represent the visible page')
        return locked
    ordered = sorted(score for _, score in staged)
    if visible_low is None:
        candidates = [current_origin, *ordered]
    else:
        candidates = [current_origin, visible_low, visible_high - CODE_MAX]
        candidates.extend(score for score in ordered
                          if _feasible(score, visible_low, visible_high))
    feasible = [origin for origin in candidates if _feasible(origin, visible_low, visible_high)]
    if not feasible:
        raise ValueError('no origin can represent the visible page')
    return min(feasible, key=lambda origin: (-_count_fit(origin, ordered), origin))


def plan_publication(staged, image, locked_origin):
    """Return the exact-installable partition for the staged entries."""
    if not staged:
        return PublicationPlan(image.descriptor.origin, (), (), ())
    visible = tuple(image.scores().items())
    if visible:
        visible_low = min(score for _, score in visible)
        visible_high = max(score for _, score in visible)
    else:
        # An empty device page imposes no constraint on the next origin.
        visible_low, visible_high = None, None
    origin = _choose_origin(staged, visible_low, visible_high,
                            image.descriptor.origin, locked_origin)
    adopted = tuple((name, score) for name, score in staged
                    if origin <= score <= origin + CODE_MAX)
    held = tuple(sorted(name for name, score in staged
                        if not origin <= score <= origin + CODE_MAX))
    return PublicationPlan(origin, visible, adopted, held)
