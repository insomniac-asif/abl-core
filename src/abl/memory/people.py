"""People profiles — Lis's model of the humans in the operator's life.

The Alice/Jordan class of bug (recall losing or contradicting who someone is) comes
from facts living only as scattered notes / ABL's own restatements, never as a
durable, operator-confirmed record. A profile fixes that: Lis DRAFTS a profile per
person from memory, the operator VERIFIES it (hybrid — approve the whole draft in
one tap; any low-confidence field is flagged for an explicit confirm), and a
confirmed profile is then injected HIGH-PRIORITY into recall whenever that person
is mentioned, so it can never be crowded out by recency again.

Storage is Lis's domain: a single JSON document the body persists under the
canonical data dir. No model dependency lives here — drafting takes an injected
``reply_fn`` so the body can supply Mistral / Cookbook / whatever.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

# Confidence below this flags a field for explicit operator confirmation in the
# hybrid verify flow (approve-whole, confirm-the-shaky-ones).
LOW_CONFIDENCE = 0.6

# Common words that capitalize mid-sentence but aren't people — keeps the
# frequency extractor from inventing "profiles" for noise.
_NOT_NAMES = {
    "I", "I'm", "I've", "The", "This", "That", "There", "Then", "They", "Today",
    "Tonight", "Tomorrow", "Yesterday", "You", "Your", "We", "He", "She", "It",
    "But", "And", "So", "Not", "No", "Yes", "Maybe", "Because", "When", "What",
    "Why", "How", "Who", "Where", "If", "Operator", "ABL", "Aurora", "Borea", "Lis",
    "Discord", "Hawaii", "NYC", "Queens", "America", "God", "Spider", "Bengali",
    "Greek", "Norse", "Mercury", "Red", "Moonlight", "Now", "Here", "Both", "Just",
    "Based", "Still", "Even", "Also", "Stop", "Welcome", "Both", "Once", "Every",
    "Some", "Most", "Such", "Only", "Both",
}


@dataclass(frozen=True)
class ProfileField:
    """One verifiable claim about a person, with provenance + confidence."""
    key: str               # e.g. "relationship", "status", "fact"
    value: str
    confidence: float = 0.5
    confirmed: bool = False
    source_ids: tuple[str, ...] = ()

    @property
    def needs_confirm(self) -> bool:
        return not self.confirmed and self.confidence < LOW_CONFIDENCE


@dataclass
class PersonProfile:
    name: str
    fields: list[ProfileField] = field(default_factory=list)
    note_count: int = 0
    confirmed: bool = False        # operator approved the profile as a whole
    updated_at: str = ""
    # Operator-set DISPLAY name. Profiles are keyed by how the source spelled
    # the person (often a Discord username like "nico"); this is what the UI
    # shows instead. Display-only — renaming NEVER rekeys the profile, and the
    # alias registry stays the canonical identity map.
    display_name: str = ""
    # Alternate spellings/nicknames that should ALSO resolve to this profile
    # (e.g. nico -> ["Sandra","Nico"], aaliyah -> ["Aliyah"]). Bridges the
    # canonical store to how the operator actually refers to people. Only multi-char
    # aliases (>=3) are matched in names_in — single-letter imsg initials
    # ("j","z") would false-positive on ordinary words.
    aliases: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["fields"] = [asdict(f) for f in self.fields]
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "PersonProfile":
        flds = [ProfileField(**{**f, "source_ids": tuple(f.get("source_ids", ()))})
                for f in d.get("fields", [])]
        return cls(name=d["name"], fields=flds, note_count=d.get("note_count", 0),
                   confirmed=d.get("confirmed", False),
                   updated_at=d.get("updated_at", ""),
                   display_name=d.get("display_name", ""),
                   aliases=list(d.get("aliases", [])))

    def render(self) -> str:
        """One compact block for injection into recall context."""
        head = (f"{self.display_name} ({self.name}):" if self.display_name
                else f"{self.name}:")
        lines = [head]
        for f in self.fields:
            if f.value.strip():
                lines.append(f"  - {f.key}: {f.value}")
        return "\n".join(lines)


def _person_contexts(name: str, text: str) -> int:
    """How many times ``name`` appears in a human-like context in ``text``.

    Concepts/section-headers ("Index", "Room", "Code") recur but never sit in
    possessive or speech/relation contexts, so requiring ≥1 of these cuts the
    capitalized-noise without an endless stopword list.
    """
    n = re.escape(name)
    pats = (
        rf"\b{n}['’]s\b",                                              # Alice's
        rf"\b{n}\s+(said|told|asked|wants?|likes?|loves?|played|texted|"
        rf"funded|knows?|met|broke|dated|feels?|is|was|does|did|has|had)\b",
        rf"\b(with|to|about|and|told|met|saw|texted|miss|love|like)\s+{n}\b",
    )
    return sum(len(re.findall(p, text, flags=re.IGNORECASE)) for p in pats)


def extract_people(notes: list, *, min_mentions: int = 4,
                   known: list[str] | None = None) -> dict[str, list[str]]:
    """Cluster note ids by the person they mention.

    ``notes`` is any iterable of objects with ``.id`` and ``.content``. A name
    qualifies as a person if it's in the ``known`` seed, OR it recurs at least
    ``min_mentions`` times AND appears in human contexts (possessive / speech /
    relation) at least twice. Returns ``{name: [note_id, ...]}`` by mention count.
    """
    seed = {n for n in (known or [])}
    counts: dict[str, int] = {}
    ctx: dict[str, int] = {}
    for n in notes:
        content = n.content or ""
        for tok in set(re.findall(r"\b[A-Z][a-z]{2,}\b", content)):
            if tok in _NOT_NAMES:
                continue
            counts[tok] = counts.get(tok, 0) + content.count(tok)
            ctx[tok] = ctx.get(tok, 0) + _person_contexts(tok, content)
    keep = {name for name, c in counts.items()
            if c >= min_mentions and ctx.get(name, 0) >= 2} | seed

    buckets: dict[str, list[str]] = {name: [] for name in keep}
    for n in notes:
        content = n.content or ""
        for name in keep:
            if re.search(r"\b" + re.escape(name) + r"\b", content):
                buckets[name].append(str(n.id))
    buckets = {k: v for k, v in buckets.items() if v}
    return dict(sorted(buckets.items(), key=lambda kv: -len(kv[1])))


def names_in(message: str, profiles: dict[str, PersonProfile]) -> list[str]:
    """Which profiled people are named in this message (case-insensitive).
    Matches the profile key (how the source spelled them) OR the operator-set
    display name — the operator says "Nico", the profile is keyed "nico"."""
    low = (message or "").lower()
    hits = []
    for name, p in profiles.items():
        candidates = [name]
        dn = getattr(p, "display_name", "") or ""
        if dn:
            candidates.append(dn)
        for a in (getattr(p, "aliases", None) or []):
            if a and len(a.strip()) >= 3:   # skip 1-2 char initials (j/z) — collide with words
                candidates.append(a)
        if any(re.search(r"\b" + re.escape(c.lower()) + r"\b", low)
               for c in candidates):
            hits.append(name)
    return hits


def profile_context(message: str, profiles: dict[str, PersonProfile],
                    *, confirmed_only: bool = True) -> str:
    """High-priority recall block for any profiled person named in the message."""
    hits = names_in(message, profiles)
    blocks = []
    for name in hits:
        p = profiles[name]
        if confirmed_only and not p.confirmed:
            continue
        blocks.append(p.render())
    if not blocks:
        return ""
    return ("Confirmed people in the operator's life (operator-verified ground "
            "truth). These describe OTHER people — the operator is the operator (also "
            "'ash'), he is NOT any of the people below. When he asks 'who is X to "
            "me', tell him about X and X's relationship TO him; never address him "
            "as X or assume he is X.\n"
            + "\n".join(blocks))


# Kinship/relationship synonyms → the relation words that appear in a profile's
# "relationship" field. Lets "tell me about my sister" resolve to the profile whose
# relationship IS a sister, instead of falling through to noisy semantic recall and
# confabulating the nearest (often romantic) person — the Alice/Jordan recall class.
_RELATION_SYNONYMS = {
    "sister": ("sister", "sis"),
    "brother": ("brother", "bro"),
    "sibling": ("sibling", "sister", "brother"),
    "mom": ("mom", "mum", "mother", "mama"),
    "dad": ("dad", "father", "papa"),
    "parent": ("parent", "mom", "mother", "dad", "father"),
    "ex": ("ex", "ex-girlfriend", "ex girlfriend", "ex-boyfriend", "ex boyfriend",
           "ex-partner", "ex partner"),
    "girlfriend": ("girlfriend", "gf"),
    "boyfriend": ("boyfriend", "bf"),
    "partner": ("partner", "girlfriend", "boyfriend"),
    "wife": ("wife", "spouse"),
    "husband": ("husband", "spouse"),
    "crush": ("crush",),
    "cousin": ("cousin",),
    "aunt": ("aunt", "auntie"),
    "uncle": ("uncle",),
    "friend": ("friend", "homie"),
    "bestie": ("bestie", "best friend"),
    "roommate": ("roommate", "flatmate"),
    "coworker": ("coworker", "colleague"),
    "boss": ("boss", "manager"),
}
# Possessive relation phrase: "my sister", "his ex", "her best friend".
_REL_POSSESSIVE_RE = re.compile(
    r"\b(?:my|his|her|their|our)\s+(?:"
    r"sister|sis|brother|bro|sibling|mom|mum|mother|mama|dad|father|papa|parent|"
    r"ex|ex-girlfriend|ex-boyfriend|girlfriend|gf|boyfriend|bf|partner|wife|"
    r"husband|spouse|crush|cousin|aunt|auntie|uncle|friend|homie|bestie|"
    r"best friend|roommate|flatmate|coworker|colleague|boss|manager"
    r")\b")


def relation_asked(message: str) -> str | None:
    """If the message asks about a person BY RELATION ('my sister', 'his ex'),
    return the canonical relation key ('sister'); else None."""
    m = _REL_POSSESSIVE_RE.search((message or "").lower())
    if not m:
        return None
    word = m.group(0).split()[-1]                 # the relation token
    for key, syns in _RELATION_SYNONYMS.items():
        if word == key or word in syns:
            return key
    return word


def profile_by_relation(relation: str, profiles: dict[str, PersonProfile],
                        *, confirmed_only: bool = True) -> str:
    """Resolve a relation word ('sister') to the matching confirmed profile(s) by
    their 'relationship' field and render them. Returns '' if NONE match — the
    caller should then ABSTAIN (say there's no confirmed record) rather than guess."""
    syns = _RELATION_SYNONYMS.get(relation, (relation,))
    blocks = []
    for p in profiles.values():
        if confirmed_only and not p.confirmed:
            continue
        rel = ""
        for f in p.fields:
            if f.key == "relationship":
                rel = (f.value or "").lower()
                break
        if rel and any(re.search(r"\b" + re.escape(s) + r"\b", rel) for s in syns):
            blocks.append(p.render())
    if not blocks:
        return ""
    return ("Confirmed people in the operator's life (operator-verified ground "
            "truth), matched by relationship — describe this person and their "
            "relationship TO the operator:\n" + "\n".join(blocks))


_DRAFT_PROMPT = (
    "You are Lis, ABL's memory. From the operator's own notes below about \"{name}\", "
    "decide if {name} is a REAL PERSON in his life (not a concept, tool, place, song, "
    "or AI). Companies, organizations, employers, and stores are NOT people — e.g. "
    "Staples is where the operator works, not a person; for any such name set "
    "is_person false. An employment/org mention belongs as a fact on the HUMAN's "
    "profile ('works at X'), never as its own profile. "
    "Respond with ONLY a JSON object, no prose:\n"
    '{{"is_person": true/false, "relationship": "...", "status": "...", '
    '"facts": ["short fact", ...], "confidence": 0.0-1.0}}\n'
    "Rules: relationship = who they are to him (e.g. 'ex-girlfriend', 'friend'). "
    "status = current state (e.g. 'broke up Dec 2025', 'close friend'). facts = up to "
    "5 short, concrete, important things, each only if the notes support it. Set "
    "confidence to how sure you are overall. If not a person, set is_person false and "
    "leave the rest empty. Only use what the notes say — do not invent.\n\n"
    "NOTES about {name}:\n{notes}"
)


def draft_profile(name: str, note_texts: list[str], reply_fn,
                  source_ids: list[str] | None = None) -> PersonProfile | None:
    """Draft a profile for ``name`` via an injected ``reply_fn(prompt)->str`` that
    returns JSON. Returns None if the model judges it's not a real person. Field
    confidences seed the hybrid-verify flagging; nothing is confirmed yet."""
    sample = "\n".join(f"- {t[:200]}" for t in note_texts[:25] if t)
    prompt = _DRAFT_PROMPT.format(name=name, notes=sample)
    try:
        raw = reply_fn(prompt) or ""
    except Exception:
        return None
    m = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        data = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    if not data.get("is_person"):
        return None
    conf = float(data.get("confidence", 0.5) or 0.5)
    src = tuple(source_ids or ())
    fields: list[ProfileField] = []
    if data.get("relationship"):
        fields.append(ProfileField("relationship", str(data["relationship"]), conf,
                                   source_ids=src))
    if data.get("status"):
        fields.append(ProfileField("status", str(data["status"]), conf, source_ids=src))
    for fact in (data.get("facts") or [])[:5]:
        if str(fact).strip():
            fields.append(ProfileField("fact", str(fact), conf, source_ids=src))
    if not fields:
        return None
    return PersonProfile(name=name, fields=fields, note_count=len(note_texts))


class PeopleStore:
    """Lis's people document. JSON at ``path``; load/get/save/confirm."""

    def __init__(self, path: str | Path):
        self.path = str(path)
        if not self.path.endswith(".json"):
            self.path += ".json"
        self.profiles: dict[str, PersonProfile] = {}
        self._load()

    def _load(self) -> None:
        try:
            with open(self.path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.profiles = {k: PersonProfile.from_dict(v) for k, v in raw.items()}
        except (FileNotFoundError, json.JSONDecodeError):
            self.profiles = {}

    def save(self) -> None:
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({k: v.to_dict() for k, v in self.profiles.items()}, f, indent=2)
        Path(tmp).replace(self.path)

    def upsert(self, profile: PersonProfile) -> None:
        self.profiles[profile.name] = profile
        self.save()

    def get(self, name: str) -> PersonProfile | None:
        return self.profiles.get(name)

    def remove(self, name: str) -> bool:
        if name in self.profiles:
            del self.profiles[name]
            self.save()
            return True
        return False

    def set_display_name(self, name: str, display_name: str
                         ) -> PersonProfile | None:
        """Operator sets/clears how a profile is SHOWN (e.g. "nico" → "Nico").
        Display-only: the profile is never rekeyed (the key + alias registry
        stay the canonical identity), so provenance and lookups are untouched.
        Case-insensitive on ``name``; returns the profile or None if unknown."""
        p = self.profiles.get(name)
        if p is None:
            lo = (name or "").lower()
            for nm, cand in self.profiles.items():
                if nm.lower() == lo:
                    p = cand
                    break
        if p is None:
            return None
        p.display_name = str(display_name or "").strip()[:80]
        self.save()
        return p

    def pending(self) -> list[PersonProfile]:
        """Drafts awaiting verification (whole profile unconfirmed, or any field
        still flagged low-confidence)."""
        out = []
        for p in self.profiles.values():
            if not p.confirmed or any(f.needs_confirm for f in p.fields):
                out.append(p)
        return out

    def replace_fields(self, name: str, pairs: list[tuple[str, str]], *,
                       confirmed: bool = True, create: bool = False
                       ) -> PersonProfile | None:
        """Full editor save: replace a person's fields with ``pairs`` (key, value),
        in order. Empty pairs are dropped. ``create`` makes a new person if missing.
        Lets the operator edit/add/remove/reorder freely — not just confirm a draft."""
        p = self.profiles.get(name)
        if p is None:
            if not create:
                return None
            p = PersonProfile(name=name)
            self.profiles[name] = p
        p.fields = [ProfileField(key=k.strip(), value=v.strip(), confidence=1.0,
                                 confirmed=confirmed)
                    for k, v in pairs if k.strip() and v.strip()]
        p.confirmed = confirmed
        self.save()
        return p

    def confirm(self, name: str, *, approved_field_keys: list[str] | None = None,
                edits: dict[str, str] | None = None) -> PersonProfile | None:
        """Hybrid verify: mark the whole profile confirmed; mark the listed fields
        confirmed (default: all); apply any ``edits`` {key: new_value}."""
        p = self.profiles.get(name)
        if p is None:
            return None
        edits = edits or {}
        keys = set(approved_field_keys) if approved_field_keys is not None else None
        new_fields = []
        for f in p.fields:
            value = edits.get(f.key, f.value)
            confirmed = True if keys is None else (f.key in keys)
            new_fields.append(ProfileField(
                key=f.key, value=value,
                confidence=1.0 if confirmed else f.confidence,
                confirmed=confirmed, source_ids=f.source_ids))
        p.fields = new_fields
        p.confirmed = True
        self.save()
        return p
