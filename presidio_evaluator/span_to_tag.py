import re

import spacy
from spacy.tokens import Doc

loaded_spacy = {}

_SCHEME_PREFIX_RE = re.compile(r"^([BIOELSU])-(.+)$", re.IGNORECASE)


def get_spacy(loaded_spacy=loaded_spacy, model_version="en_core_web_sm"):
    if model_version not in loaded_spacy:
        print(f"loading model {model_version}")
        loaded_spacy[model_version] = spacy.load(model_version)
    return loaded_spacy[model_version]


def tokenize(text, model_version="en_core_web_sm") -> Doc:
    return get_spacy(model_version=model_version)(text)


def _get_detailed_tags_for_span(scheme: str, cur_tags: list[str]) -> list[str]:
    """
    Replace IO tags (e.g. O PERSON PERSON) with BIO/BILUO tags.
    """

    if all(tag == "O" for tag in cur_tags):
        return cur_tags

    return_tags = []
    if len(cur_tags) == 1:
        if scheme == "BILUO":
            return_tags.append(f"U-{cur_tags[0]}")
        else:
            return_tags.append(f"B-{cur_tags[0]}")
    elif len(cur_tags) > 0:
        tg = cur_tags[0]
        for j in range(0, len(cur_tags)):
            if j == 0:
                return_tags.append(f"B-{tg}")
            elif j == len(cur_tags) - 1:
                if scheme == "BILUO":
                    return_tags.append(f"L-{tg}")
                else:
                    return_tags.append(f"I-{tg}")
            else:
                return_tags.append(f"I-{tg}")
    return return_tags


def _sort_spans(start, end, tag, score, span_id):
    if len(start) > 0:
        tpl = [
            (a, b, c, d, e)
            for a, b, c, d, e in sorted(
                zip(start, end, tag, score, span_id, strict=False),
                key=lambda pair: pair[0],
            )
        ]
        start, end, tag, score, span_id = [
            [x[i] for x in tpl] for i in range(len(tpl[0]))
        ]
    return start, end, tag, score, span_id


def _handle_overlaps(start, end, tag, score, span_id):
    start, end, tag, score, span_id = _sort_spans(start, end, tag, score, span_id)
    if len(start) == 0:
        return start, end, tag, score, span_id
    number_of_spans = len(start)
    i = 0
    while i < number_of_spans - 1:
        for j in range(i + 1, number_of_spans):
            # Span j intersects with span i
            if start[i] <= start[j] <= end[i]:
                # i's score is higher, remove intersecting part
                if score[i] > score[j]:
                    # j is contained within i but has lower score, remove
                    if start[i] <= end[j] <= end[i]:
                        score[j] = 0
                    # else, j continues after i ended:
                    else:
                        start[j] = end[i] + 1
                # j's score is higher, break i
                # If i finishes after j ended, split i
                elif end[j] < end[i]:
                    # create new span at the end; the segment is still the same
                    # input span, so it keeps i's identity
                    start.append(end[j] + 1)
                    end.append(end[i])
                    score.append(score[i])
                    tag.append(tag[i])
                    span_id.append(span_id[i])
                    number_of_spans += 1
                    # truncate the current i to end at start(j)
                    end[i] = start[j] - 1
                # else, i finishes before j ended. truncate i
                else:
                    end[i] = start[j] - 1

        i += 1
    start, end, tag, score, span_id = _sort_spans(start, end, tag, score, span_id)
    return start, end, tag, score, span_id


def _drop_empty_segments(text, start, end, tag, score, span_id):
    """Drop segments left by overlap trimming that cover no text.

    Such a segment would otherwise be attached to the neighbouring token.
    """
    keep = [i for i in range(len(start)) if text[start[i] : end[i]].strip()]
    return tuple([col[i] for i in keep] for col in (start, end, tag, score, span_id))


def resolve_span_segments(
    text: str,
    starts: list[int],
    ends: list[int],
    tags: list[str],
    scores: list[float] | None = None,
) -> list[tuple[int, int, str, int]]:
    """Resolve overlaps between character spans into disjoint segments.

    Returns ``(start, end, tag, span_id)`` per segment, where ``span_id`` is
    the index of the input span the segment came from. A span split by a
    higher-scored overlapping span yields two segments with the same id, and
    segments covering no text (whitespace only) are dropped. This is the
    exact coverage :func:`span_to_tag` tags tokens from, so callers that
    need character offsets (``BaseModel.predict_dataset``) stay consistent
    with the token labels.
    """
    if not scores:
        scores = [0.5 for _ in starts]
    # Copy: _handle_overlaps mutates its inputs.
    starts, ends, tags, scores, span_ids = _handle_overlaps(
        list(starts), list(ends), list(tags), list(scores), list(range(len(starts)))
    )
    starts, ends, tags, _scores, span_ids = _drop_empty_segments(
        text, starts, ends, tags, scores, span_ids
    )
    return list(zip(starts, ends, tags, span_ids, strict=True))


def segment_tags_token(
    segment_start: int, segment_end: int, token_idx: int, token_len: int
) -> bool:
    """True when a span segment labels a token in :func:`span_to_tag`.

    A token is labelled when the segment covers the token's first character,
    or when the whole segment falls inside the token (a prediction covering
    part of one token, e.g. the domain of an email address).
    """
    if segment_start <= token_idx < segment_end:
        return True
    return (
        token_idx <= segment_start <= token_idx + token_len
        and token_idx <= segment_end <= token_idx + token_len
    )


def span_to_tag(
    scheme: str,
    text: str,
    starts: list[int],
    ends: list[int],
    tags: list[str],
    scores: list[float] | None = None,
    tokens: Doc | list[str] | None = None,
    token_model_version: str = "en_core_web_sm",  # noqa: S107
    return_span_ids: bool = False,
    start_indices: list[int] | None = None,
) -> list[str] | tuple[list[str], list[int | None]]:
    """Convert character spans to one tag per token in the IO, BIO or BILUO scheme.

    :param return_span_ids: also return, per token, the index of the input span
        that tagged it (None for O); a span split by an overlap keeps one id.
    :param start_indices: character offset of each token; required when
        ``tokens`` are plain strings rather than a spaCy Doc.
    """

    segments = resolve_span_segments(text, starts, ends, tags, scores)

    if not tokens:
        tokens = tokenize(text, token_model_version)
    if isinstance(tokens, Doc):
        offsets = [(token.idx, len(token.text)) for token in tokens]
    else:
        if start_indices is None or len(start_indices) != len(tokens):
            raise ValueError(
                "start_indices must be given, one per token, when tokens are strings"
            )
        offsets = [(idx, len(str(token))) for token, idx in zip(tokens, start_indices)]

    io_tags = []
    token_span_ids: list[int | None] = []
    for token_idx, token_len in offsets:
        for seg_start, seg_end, seg_tag, seg_id in segments:
            if segment_tags_token(seg_start, seg_end, token_idx, token_len):
                io_tags.append(seg_tag)
                token_span_ids.append(seg_id)
                break
        else:
            io_tags.append("O")
            token_span_ids.append(None)

    out_tags = io_tags if scheme == "IO" else io_to_scheme(io_tags, scheme)
    if return_span_ids:
        return out_tags, token_span_ids
    return out_tags


def tags_to_span_ids(tags: list[str]) -> list[int | None]:
    """Derive a per-token entity instance id (None for ``O``) from IO, BIO, BILUO or BIOES tags.

    IO tags carry no boundaries, so two adjacent entities of the same type share an id.
    """
    ids: list[int | None] = []
    current_id = -1
    current_type: str | None = None
    for raw_tag in tags:
        tag = str(raw_tag)
        if tag == "O":
            ids.append(None)
            current_type = None
            continue
        prefix, entity_type = split_scheme_prefix(tag)
        if prefix in ("B", "U", "S") or entity_type != current_type:
            current_id += 1
        ids.append(current_id)
        current_type = entity_type
    return ids


def split_scheme_prefix(tag: str) -> tuple[str, str]:
    """Split ``B-PERSON`` into ``("B", "PERSON")``.

    Only single-letter scheme prefixes count, so a hyphenated entity name such as
    ``LOCATION-OTHER`` is returned whole as ``("", "LOCATION-OTHER")``.
    """
    m = _SCHEME_PREFIX_RE.match(tag)
    return (m.group(1).upper(), m.group(2)) if m else ("", tag)


def io_to_scheme(io_tags: list[str], scheme: str) -> list[str]:
    """Set tagging based on scheme (BIO or BILUO).
    :param io_tags: List of tags in IO (e.g. O O O PERSON PERSON O)
    :param scheme: Requested scheme (IO, BILUO or BIO)
    """

    if scheme == "IO":
        return io_tags

    if scheme == "BILOU":
        scheme = "BILUO"

    current_tag = ""
    span_index = 0
    changes = []
    for io_tag in io_tags:
        if io_tag != current_tag:
            changes.append(span_index)
        span_index += 1
        current_tag = io_tag
    changes.append(len(io_tags))
    new_return_tags = []
    for i in range(len(changes) - 1):
        new_return_tags.extend(
            _get_detailed_tags_for_span(
                scheme=scheme,
                cur_tags=io_tags[changes[i] : changes[i + 1]],
            ),
        )
    return new_return_tags
