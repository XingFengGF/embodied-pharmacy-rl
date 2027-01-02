# -*- coding: utf-8 -*-
# Vendored copy of 03_matrix_pharmacy/scripts/identity.py (v38 入包):
# 纯逻辑、无仿真器依赖，逻辑与开发侧保持一致；改动须两侧同步。
"""Pluggable drug-identity source for slot assignment (v10).

The contest scores by drug identity (slot 1-4 = specific medicines), but
through v9 the expert/env assigned pads by bin position (row order) and
nobody read the manifest drug->slot mapping: if a hidden scene shuffles
the staging order, every motion can be correct and the score is still 0.
Where identity comes from is confirmed only when the 2027-01-01 assets
land (scene.xml body naming? manifest field? vision/OCR only?), so the
assignment logic is abstracted behind a source switch NOW, with the
current position rule as the exact default:

  position    current behaviour: arm by bin half, pads by bin-y row order
  manifest    identity_map maps object name or drug name -> slot
              (slot name, 1-based slot index, or pad drug_name)
  scene_name  identity parsed from the scene body name against
              identity_map keys / pad drug_names (substring match)
  ocr         ocr_labels {object name: recognised text} matched the
              same way; the OCR engine itself is injected by the caller
              (no OCR dependency is baked in before 2027-01-01)

Non-position sources FAIL LOUDLY on an unresolved object instead of
silently falling back to position: a silent fallback is exactly the
wrong-slot-zero failure this module exists to prevent. Pure logic, no
simulator import; synthetic-tested with a shuffled manifest.
"""
from __future__ import annotations

SOURCES = ('position', 'manifest', 'scene_name', 'ocr')


def _pad_for_value(value, pads):
    """Resolve a mapping value to a pad dict or None.

    value: int = 1-based contest slot index into `pads` order;
    str = pad name or pad drug_name."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return pads[value - 1] if 1 <= value <= len(pads) else None
    for pad in pads:
        if value in (pad.get('name'), pad.get('drug_name')):
            return pad
    return None


def _identity_of(obj, source, identity_map, ocr_labels):
    """Identity string for one object under `source`, or None."""
    identity_map = identity_map or {}
    name = obj.get('name')
    if source == 'manifest':
        for key in (name, obj.get('drug_name')):
            if key is not None and key in identity_map:
                return identity_map[key]
        # object itself may carry its drug name and pads carry drug_name
        return obj.get('drug_name')
    if source == 'scene_name':
        if not name:
            return None
        for key in identity_map:
            if str(key) and str(key) in str(name):
                return identity_map[key]
        return name        # matched against pad drug_name/name below
    if source == 'ocr':
        text = (ocr_labels or {}).get(name) or obj.get('ocr_text')
        if not text:
            return None
        for key in identity_map:
            if str(key) and str(key) in str(text):
                return identity_map[key]
        return text
    raise ValueError('unknown identity source %r (want %s)'
                     % (source, SOURCES))


def resolve_pad(obj, pads, source='manifest', identity_map=None,
                ocr_labels=None):
    """Pad for one object under an identity source, or None."""
    ident = _identity_of(obj, source, identity_map, ocr_labels)
    if ident is None:
        return None
    pad = _pad_for_value(ident, pads)
    if pad is not None:
        return pad
    # identity string may be a drug name matching a pad's drug_name, or a
    # scene/ocr string containing it
    for pad in pads:
        for key in (pad.get('drug_name'), pad.get('name')):
            if key and (str(ident) == str(key) or str(key) in str(ident)):
                return pad
    return None


def assign_slots(objects, pads_by_arm, bin_center_x, source='position',
                 identity_map=None, ocr_labels=None, all_pads=None):
    """{object name: (arm, pad)} for every object.

    objects: [{'name', 'center', 'kind', optional 'drug_name'/'ocr_text'}]
    pads_by_arm: {'left': [pad...], 'right': [pad...]} canonical order
    all_pads: contest slot order for 1-based index mapping (default:
    left pads then right pads -- pass the scene slot order explicitly
    when slot indices are contest-global)."""
    if source not in SOURCES:
        raise ValueError('unknown identity source %r (want %s)'
                         % (source, SOURCES))
    out = {}
    if source == 'position':
        for arm, pads in pads_by_arm.items():
            objs = [o for o in objects
                    if (float(o['center'][0]) < bin_center_x)
                    == (arm == 'left')]
            objs.sort(key=lambda o: float(o['center'][1]))
            for i, o in enumerate(objs):
                if i < len(pads):
                    out[o['name']] = (arm, pads[i])
        return out
    pads = list(all_pads) if all_pads else \
        [p for arm in ('left', 'right') for p in pads_by_arm.get(arm, [])]
    used = {}
    for o in objects:
        pad = resolve_pad(o, pads, source, identity_map, ocr_labels)
        if pad is None:
            raise ValueError(
                'identity source %r cannot resolve object %r '
                '(drug_name=%r); refusing silent position fallback -- '
                'confirm identity origin (2027-01-01 checklist) and fix '
                'identity_map/ocr_labels' % (source, o.get('name'),
                                             o.get('drug_name')))
        if pad['name'] in used:
            raise ValueError(
                'identity source %r assigns pad %r to both %r and %r'
                % (source, pad['name'], used[pad['name']], o.get('name')))
        used[pad['name']] = o.get('name')
        out[o['name']] = (pad.get('arm', 'right'), pad)
    return out


def identity_config(manifest_data, override_source=None,
                    override_map=None):
    """(source, identity_map) from manifest 'identity' block + overrides.

    Manifest shape (2027-01-01 fill-in):
      "identity": {"source": "manifest|scene_name|ocr|position",
                   "map": {"<object or drug name>": <slot index|name>}}
    Absent block = position (current behaviour, unchanged)."""
    block = (manifest_data or {}).get('identity') or {}
    source = override_source or block.get('source') or 'position'
    if source not in SOURCES:
        raise ValueError('manifest identity.source %r not in %s'
                         % (source, SOURCES))
    return source, (override_map if override_map is not None
                    else block.get('map') or {})
