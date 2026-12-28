---
name: Feature or experiment proposal
about: Suggest a code improvement, documentation change, or research experiment
title: "[proposal] "
labels: enhancement
assignees: ''
---

## Summary

What would you like to see added or changed?

## Motivation

Why is it useful for BioBrain? Link the relevant result, protocol, or limitation
if one exists.

## Proposed approach

A short sketch of the implementation, experiment, or documentation change.
Include the smallest useful version first.

## Scope and constraints

- Files or modules likely affected:
- Does this touch frozen benchmarks, existing results, or provenance records?
  (Frozen tasks and recorded results must not be edited; propose additions or
  documented amendments instead.)
- Cost estimate for any training/rental work (params, tokens, VRAM, wall time,
  expected spend), and whether a cheap synthetic or fast-gate test comes first:
- Does this require held-out evaluation data? If yes, explain how leakage will
  be prevented and how the frozen splits stay untouched:

## Tests and success criteria

What would count as success or an honest negative? Which controls and tests
should be included?

## Alternatives considered

Other approaches or why this could be simpler.

## Checklist

- [ ] I searched existing issues and result notes for related work.
- [ ] This proposal does not ask to train on or expose frozen evaluation data.
- [ ] I have not included secrets, checkpoints, raw corpora, or personal data.
